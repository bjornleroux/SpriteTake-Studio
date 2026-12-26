using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

namespace SpriteStudio.Character.Editor
{
    /// <summary>Builds the Animator controller from the bundle's controller template.
    ///
    /// One state per template state (variant tiers become a sub-state machine entered by the
    /// variant parameter), one state per gait-change clip. Gait changes start only at an open
    /// window from the matching foot (_WindowOpen, _EntrySide) and hand over to the target loop
    /// at the frame they were drawn to meet. Sprites do not blend: every transition is instant.</summary>
    public static class AnimatorControllerGenerator
    {
        const float Epsilon = 1e-4f;

        public static AnimatorController Generate(string path, BundleIndex index, Dictionary<string, ClipData> clips)
        {
            var controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(path) ?? AnimatorController.CreateAnimatorControllerAtPath(path);
            Clear(controller);
            var kinds = new Dictionary<string, string>();
            foreach (var parameter in index.Template.Parameters)
            {
                kinds[parameter.Name] = parameter.Type;
                controller.AddParameter(parameter.Name, parameter.Type switch
                {
                    "int" => AnimatorControllerParameterType.Int,
                    "bool" => AnimatorControllerParameterType.Bool,
                    "trigger" => AnimatorControllerParameterType.Trigger,
                    _ => AnimatorControllerParameterType.Float,
                });
            }
            controller.AddParameter(SpriteCharacterController.WindowOpenParameter, AnimatorControllerParameterType.Bool);
            controller.AddParameter(SpriteCharacterController.EntrySideParameter, AnimatorControllerParameterType.Int);
            var root = controller.layers[0].stateMachine;

            var states = new Dictionary<string, AnimatorState>();
            var machines = new Dictionary<string, AnimatorStateMachine>();
            var stateDocs = index.Template.States.ToDictionary(s => s.Name);
            int n = 0;
            foreach (var state in index.Template.States)
            {
                var position = new Vector3(300 + 250 * (n % 4), 100 * (n / 4) + 50, 0);
                n++;
                // A state whose clips are not in the bundle (a draft) is left out, with every transition to or from it.
                if (state.Clips.All(c => Motion(clips, c) == null)) continue;
                if (state.Variants != null && state.Clips.Count > 1)
                {
                    var machine = root.AddStateMachine(state.Name, position);
                    machines[state.Name] = machine;
                    AnimatorState last = null;
                    foreach (var tier in state.Variants.Tiers.Where(t => Motion(clips, t.Clip) != null).OrderBy(t => t.Max))
                    {
                        var tierState = machine.AddState(tier.Clip);
                        tierState.motion = Motion(clips, tier.Clip);
                        var entry = machine.AddEntryTransition(tierState);
                        entry.AddCondition(AnimatorConditionMode.Less, tier.Max + Epsilon, state.Variants.Parameter);
                        var leave = tierState.AddExitTransition();
                        Instant(leave, exitTime: true);
                        last = tierState;
                    }
                    machine.defaultState = last;
                    continue;
                }
                var animatorState = root.AddState(state.Name, position);
                animatorState.motion = Motion(clips, state.Clips[0]);
                states[state.Name] = animatorState;
            }
            if (states.TryGetValue(index.Template.DefaultState, out var initial)) root.defaultState = initial;

            foreach (var transition in index.Template.Transitions)
            {
                var source = stateDocs[transition.From];
                if (transition.Kind == "gait_change")
                {
                    if (!states.ContainsKey(transition.From) || !states.ContainsKey(transition.To)) continue;
                    var present = transition.Clips.Where(c => Motion(clips, c) != null).ToList();
                    foreach (var clipName in present)
                    {
                        var bridge = root.AddState(clipName, new Vector3(300 + 250 * (n % 4), 100 * (n / 4) + 50, 0));
                        n++;
                        bridge.motion = Motion(clips, clipName);
                        var enter = states[transition.From].AddTransition(bridge);
                        Instant(enter, exitTime: false);
                        AddConditions(enter, transition.Conditions, kinds);
                        enter.AddCondition(AnimatorConditionMode.If, 0, SpriteCharacterController.WindowOpenParameter);
                        clips.TryGetValue(clipName, out var data);
                        // With both feet drawn, each clip starts from its own foot; the left one also covers windows
                        // that name no side. With one foot drawn, that clip starts from any window.
                        if (data != null && present.Count > 1 && data.side != HubSide.None)
                            enter.AddCondition(data.side == HubSide.Right ? AnimatorConditionMode.Equals : AnimatorConditionMode.NotEqual,
                                               (int)HubSide.Right, SpriteCharacterController.EntrySideParameter);
                        var leave = bridge.AddTransition(states[transition.To]);
                        Instant(leave, exitTime: true);
                        if (data != null) leave.offset = ResumeOffset(clips, data.exit);
                    }
                    continue;
                }
                var from = Transition(root, states, machines, transition.From, transition.To);
                if (from == null) continue;
                bool exitTime = transition.Kind == "exit_time"
                                || (source.Kind == "one_shot" && source.Interrupt == "committed" && transition.Kind != "trigger");
                if (from is AnimatorStateTransition stateTransition) Instant(stateTransition, exitTime);
                AddConditions(from, transition.Conditions, kinds);
                bool loopSource = source.Kind == "loop" || source.Kind == "hold";
                if (loopSource && transition.Kind != "exit_time" && transition.Interrupt != "cancel_anywhere")
                    from.AddCondition(AnimatorConditionMode.If, 0, SpriteCharacterController.WindowOpenParameter);
            }
            EditorUtility.SetDirty(controller);
            return controller;
        }

        static Motion Motion(Dictionary<string, ClipData> clips, string name) => clips.TryGetValue(name, out var data) ? data.clip : null;

        /// <summary>Where the loop resumes after a clip that hands over to it, as normalized time: the loop frame after
        /// the one the clip's last picture matches, so that picture does not show twice.</summary>
        public static float ResumeOffset(Dictionary<string, ClipData> clips, Handover exit)
        {
            if (!exit.present || exit.loopFrameCount <= 0) return 0f;
            int next = (exit.loopFrame + 1) % exit.loopFrameCount;
            if (clips.TryGetValue(exit.clip ?? "", out var loop) && loop.duration > 0 && next < loop.FrameCount)
                return loop.frameTimes[next] / loop.duration;
            return (float)next / exit.loopFrameCount;
        }

        static AnimatorTransitionBase Transition(AnimatorStateMachine root, Dictionary<string, AnimatorState> states,
                                                 Dictionary<string, AnimatorStateMachine> machines, string from, string to)
        {
            if (states.TryGetValue(from, out var source))
            {
                if (states.TryGetValue(to, out var target)) return source.AddTransition(target);
                if (machines.TryGetValue(to, out var machine)) return source.AddTransition(machine);
            }
            else if (machines.TryGetValue(from, out var sourceMachine))
            {
                if (states.TryGetValue(to, out var target)) return root.AddStateMachineTransition(sourceMachine, target);
                if (machines.TryGetValue(to, out var machine)) return root.AddStateMachineTransition(sourceMachine, machine);
            }
            Debug.LogWarning($"SpriteTake Studio: transition {from} -> {to} names a state that was not imported.");
            return null;
        }

        static void Instant(AnimatorStateTransition transition, bool exitTime)
        {
            transition.duration = 0;
            transition.hasFixedDuration = true;
            transition.hasExitTime = exitTime;
            transition.exitTime = exitTime ? 1 : 0;
            transition.canTransitionToSelf = false;
        }

        static void AddConditions(AnimatorTransitionBase transition, List<ConditionDoc> conditions, Dictionary<string, string> kinds)
        {
            foreach (var condition in conditions)
            {
                kinds.TryGetValue(condition.Parameter, out var kind);
                float value = condition.Value is bool flag ? (flag ? 1 : 0) : System.Convert.ToSingle(condition.Value ?? 0);
                if (kind == "trigger") { transition.AddCondition(AnimatorConditionMode.If, 0, condition.Parameter); continue; }
                if (kind == "bool")
                {
                    bool wanted = (value > .5f) == (condition.Op != "!=");
                    transition.AddCondition(wanted ? AnimatorConditionMode.If : AnimatorConditionMode.IfNot, 0, condition.Parameter);
                    continue;
                }
                switch (condition.Op)
                {
                    case ">": transition.AddCondition(AnimatorConditionMode.Greater, value, condition.Parameter); break;
                    case ">=": transition.AddCondition(AnimatorConditionMode.Greater, value - Epsilon, condition.Parameter); break;
                    case "<": transition.AddCondition(AnimatorConditionMode.Less, value, condition.Parameter); break;
                    case "<=": transition.AddCondition(AnimatorConditionMode.Less, value + Epsilon, condition.Parameter); break;
                    case "==": transition.AddCondition(AnimatorConditionMode.Equals, value, condition.Parameter); break;
                    case "!=": transition.AddCondition(AnimatorConditionMode.NotEqual, value, condition.Parameter); break;
                }
            }
        }

        /// <summary>Empty the controller in place (keeps its asset GUID, so Animators keep their reference).</summary>
        static void Clear(AnimatorController controller)
        {
            foreach (var parameter in controller.parameters.ToArray()) controller.RemoveParameter(parameter);
            var root = controller.layers[0].stateMachine;
            foreach (var child in root.states.ToArray()) root.RemoveState(child.state);
            foreach (var child in root.stateMachines.ToArray()) root.RemoveStateMachine(child.stateMachine);
            foreach (var transition in root.anyStateTransitions.ToArray()) root.RemoveAnyStateTransition(transition);
            foreach (var transition in root.entryTransitions.ToArray()) root.RemoveEntryTransition(transition);
        }
    }
}
