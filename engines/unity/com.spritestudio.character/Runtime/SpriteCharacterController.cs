using System;
using System.Collections.Generic;
using UnityEngine;

namespace SpriteStudio.Character
{
    /// <summary>Drives an imported character's generated Animator from game state.
    ///
    /// Set speed, grounded and vertical speed every frame and fire triggers; the generated
    /// controller does the rest. Each frame this component tells the Animator whether the
    /// current clip may be left now (_WindowOpen) and from which foot (_EntrySide), so gait
    /// changes start on the contact their clip was drawn from. Facing mirrors the sprite
    /// around its pivot; mirrored events name the other hand or foot.</summary>
    [RequireComponent(typeof(Animator))]
    [RequireComponent(typeof(SpriteRenderer))]
    public class SpriteCharacterController : MonoBehaviour
    {
        public const string WindowOpenParameter = "_WindowOpen";
        public const string EntrySideParameter = "_EntrySide";

        public CharacterDefinition definition;
        [Tooltip("Match gait playback to the actual speed so planted feet do not slide.")]
        public bool matchGaitSpeed = true;

        /// <summary>Raised for every animation event: name and anatomy (already mirrored).</summary>
        public event Action<string, Anatomy> SpriteEvent;

        public bool FacingRight { get; private set; } = true;
        public ClipData CurrentClip { get; private set; }
        public int CurrentFrame { get; private set; }

        Animator animator;
        SpriteRenderer spriteRenderer;
        readonly Dictionary<AnimationClip, ClipData> clipsByMotion = new();
        readonly HashSet<string> parameters = new();
        float speed;

        void Awake()
        {
            animator = GetComponent<Animator>();
            spriteRenderer = GetComponent<SpriteRenderer>();
            Bind(definition);
        }

        public void Bind(CharacterDefinition character)
        {
            definition = character;
            clipsByMotion.Clear();
            parameters.Clear();
            if (character == null) return;
            if (animator == null) animator = GetComponent<Animator>();
            if (character.controller != null) animator.runtimeAnimatorController = character.controller;
            foreach (var clip in character.clips)
                if (clip != null && clip.clip != null) clipsByMotion[clip.clip] = clip;
            foreach (var parameter in animator.parameters) parameters.Add(parameter.name);
            animator.applyRootMotion = false; // sprites carry no root curves; the game moves the body
        }

        public void SetSpeed(float metresPerSecond) { speed = Mathf.Abs(metresPerSecond); SetFloat("speed", speed); }
        public void SetGrounded(bool grounded) => SetBool("grounded", grounded);
        public void SetVerticalSpeed(float metresPerSecond) => SetFloat("vSpeed", metresPerSecond);
        public void Trigger(string name) { if (parameters.Contains(name)) animator.SetTrigger(name); }
        public void SetFloat(string name, float value) { if (parameters.Contains(name)) animator.SetFloat(name, value); }
        public void SetBool(string name, bool value) { if (parameters.Contains(name)) animator.SetBool(name, value); }

        public void Face(bool right)
        {
            FacingRight = right;
            if (spriteRenderer == null) spriteRenderer = GetComponent<SpriteRenderer>();
            bool authoredRight = definition == null || definition.authoredFacingRight;
            spriteRenderer.flipX = definition != null && definition.mirror && right != authoredRight;
        }

        /// <summary>Ground speed the current clip's drawing implies (m/s); 0 when it is not a measured gait.</summary>
        public float DrawnSpeed => CurrentClip != null ? CurrentClip.drawnGroundSpeed : 0f;

        void Update()
        {
            if (animator == null || definition == null) return;
            var clips = animator.GetCurrentAnimatorClipInfo(0);
            ClipData found = null;
            if (clips.Length > 0 && clips[0].clip != null)
                clipsByMotion.TryGetValue(clips[0].clip, out found);
            CurrentClip = found;
            if (CurrentClip == null) return;
            var info = animator.GetCurrentAnimatorStateInfo(0);
            float time = CurrentClip.loop ? Mathf.Repeat(info.normalizedTime, 1f) * CurrentClip.duration
                                          : Mathf.Clamp01(info.normalizedTime) * CurrentClip.duration;
            CurrentFrame = CurrentClip.FrameAt(time);
            bool open = TransitionGate.IsOpen(CurrentClip, CurrentFrame);
            SetBool(WindowOpenParameter, open);
            if (parameters.Contains(EntrySideParameter))
                animator.SetInteger(EntrySideParameter, (int)TransitionGate.WindowSide(CurrentClip, CurrentFrame));
            if (matchGaitSpeed)
                animator.speed = CurrentClip.loop && CurrentClip.drawnGroundSpeed > 0.01f && speed > 0.01f
                    ? speed / CurrentClip.drawnGroundSpeed : 1f;
        }

        /// <summary>Animation event target (generated clips call it).</summary>
        public void OnSpriteStudioEvent(AnimationEvent animationEvent)
        {
            var anatomy = (Anatomy)animationEvent.intParameter;
            bool mirrored = spriteRenderer != null && spriteRenderer.flipX && (definition == null || definition.swapAnatomy);
            if (mirrored) anatomy = Mirror(anatomy);
            SpriteEvent?.Invoke(animationEvent.stringParameter, anatomy);
        }

        public static Anatomy Mirror(Anatomy anatomy) => anatomy switch
        {
            Anatomy.LeftFoot => Anatomy.RightFoot,
            Anatomy.RightFoot => Anatomy.LeftFoot,
            Anatomy.LeftHand => Anatomy.RightHand,
            Anatomy.RightHand => Anatomy.LeftHand,
            _ => anatomy,
        };
    }
}
