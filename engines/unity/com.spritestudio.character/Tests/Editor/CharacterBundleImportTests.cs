using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using SpriteStudio.Character.Editor;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

namespace SpriteStudio.Character.Tests
{
    /// <summary>Imports the synthetic MiniPlatformer bundle (Tests/Fixtures~, written by SpriteTake Studio's
    /// tools/build_bundle_fixture.py) and checks what the importer makes of it.</summary>
    public class CharacterBundleImportTests
    {
        const string Target = "Assets/__SpriteStudioTests__/mini";
        CharacterDefinition definition;

        static string Fixture
        {
            get
            {
                var package = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(CharacterBundleImporter).Assembly);
                return Path.Combine(package.resolvedPath, "Tests", "Fixtures~", "MiniPlatformer", "mini");
            }
        }

        [SetUp]
        public void Import() => definition = CharacterBundleImporter.Import(Fixture, Target, allowDraft: true);

        [TearDown]
        public void Remove()
        {
            AssetDatabase.DeleteAsset("Assets/__SpriteStudioTests__");
            AssetDatabase.Refresh();
        }

        [Test]
        public void DraftBundleIsRefusedWithoutAllowDraft()
        {
            var error = Assert.Throws<InvalidOperationException>(() => CharacterBundleImporter.Import(Fixture, Target));
            StringAssert.Contains("draft", error.Message);
        }

        [Test]
        public void DefinitionCarriesUnitsFacingAndEveryClip()
        {
            Assert.AreEqual("mini", definition.characterId);
            Assert.AreEqual(40f, definition.pixelsPerUnit, 1e-4f);
            Assert.AreEqual("Idle", definition.defaultState);
            Assert.IsTrue(definition.authoredFacingRight);
            CollectionAssert.AreEquivalent(new[] { "Idle", "Walk", "StandToWalk", "Jump", "Fall", "Land" },
                                           definition.clips.Select(c => c.clipName).ToArray());
            Assert.IsNotNull(definition.controller);
        }

        [Test]
        public void SpritesUseBundlePixelsPerUnitAndPivots()
        {
            var walk = definition.Clip("Walk");
            string page = $"{Target}/Bundle/clips/Walk/page_000.png";
            var sprites = AssetDatabase.LoadAllAssetRepresentationsAtPath(page).OfType<Sprite>().ToList();
            Assert.AreEqual(walk.FrameCount, sprites.Count);
            foreach (var sprite in sprites)
            {
                Assert.AreEqual(40f, sprite.pixelsPerUnit, 1e-4f);
                // Every fixture frame stands on the ground line: the pivot sits on the sprite's bottom edge.
                Assert.AreEqual(0f, sprite.pivot.y, 1e-3f, sprite.name);
            }
        }

        [Test]
        public void ClipsLastExactlyAsLongAsTheExport()
        {
            foreach (var data in definition.clips)
            {
                float last = data.duration - data.frameTimes[^1];
                if (last >= 1f / data.fps - 1e-5f)
                    Assert.AreEqual(data.duration, data.clip.length, 1e-4f, data.clipName);
                else  // a last frame shorter than one period shows for one period
                    Assert.AreEqual(data.frameTimes[^1] + 1f / data.fps, data.clip.length, 1e-4f, data.clipName);
                Assert.AreEqual(data.loop, AnimationUtility.GetAnimationClipSettings(data.clip).loopTime, data.clipName);
            }
            Assert.IsTrue(definition.Clip("Walk").loop);
            Assert.IsFalse(definition.Clip("Jump").loop);
        }

        [Test]
        public void EventsBecomeAnimationEvents()
        {
            var walk = definition.Clip("Walk");
            var events = AnimationUtility.GetAnimationEvents(walk.clip);
            Assert.AreEqual(2, events.Length);
            Assert.IsTrue(events.All(e => e.functionName == CharacterBundleImporter.EventFunction && e.stringParameter == "footstep"));
            Assert.AreEqual((int)Anatomy.LeftFoot, events[0].intParameter);
            Assert.AreEqual((int)Anatomy.RightFoot, events[1].intParameter);
            Assert.AreEqual(walk.events[1].time, events[1].time, 1e-5f);
            Assert.AreEqual("takeoff", AnimationUtility.GetAnimationEvents(definition.Clip("Jump").clip).Single().stringParameter);
        }

        [Test]
        public void ControllerFollowsTheTemplate()
        {
            var controller = (AnimatorController)definition.controller;
            var parameters = controller.parameters.ToDictionary(p => p.name, p => p.type);
            Assert.AreEqual(AnimatorControllerParameterType.Float, parameters["speed"]);
            Assert.AreEqual(AnimatorControllerParameterType.Trigger, parameters["jump"]);
            Assert.AreEqual(AnimatorControllerParameterType.Bool, parameters[SpriteCharacterController.WindowOpenParameter]);
            var root = controller.layers[0].stateMachine;
            var states = root.states.ToDictionary(s => s.state.name, s => s.state);
            CollectionAssert.IsSubsetOf(new[] { "Idle", "Walk", "StandToWalk", "Jump", "Fall", "Land" }, states.Keys.ToArray());
            Assert.AreEqual(states["Idle"], root.defaultState);

            var enter = states["Idle"].transitions.Single(t => t.destinationState == states["StandToWalk"]);
            Assert.IsFalse(enter.hasExitTime);
            Assert.AreEqual(0f, enter.duration);
            Assert.IsTrue(enter.conditions.Any(c => c.parameter == "speed" && c.mode == AnimatorConditionMode.Greater && Math.Abs(c.threshold - .1f) < 1e-5));
            Assert.IsTrue(enter.conditions.Any(c => c.parameter == SpriteCharacterController.WindowOpenParameter && c.mode == AnimatorConditionMode.If));

            var handover = states["StandToWalk"].transitions.Single(t => t.destinationState == states["Walk"]);
            Assert.IsTrue(handover.hasExitTime);
            var bridge = definition.Clip("StandToWalk");
            Assert.IsTrue(bridge.exit.present);
            var walk = definition.Clip("Walk");
            int next = (bridge.exit.loopFrame + 1) % bridge.exit.loopFrameCount;
            Assert.AreEqual(walk.frameTimes[next] / walk.duration, handover.offset, 1e-5f, "resumes after the matched frame");

            var jump = states["Idle"].transitions.Single(t => t.destinationState == states["Jump"]);
            Assert.IsTrue(jump.conditions.Any(c => c.parameter == "jump" && c.mode == AnimatorConditionMode.If));
            Assert.IsTrue(jump.conditions.Any(c => c.parameter == "grounded" && c.mode == AnimatorConditionMode.If));
            var fall = states["Jump"].transitions.Single(t => t.destinationState == states["Fall"]);
            Assert.IsTrue(fall.hasExitTime, "a committed jump plays out before falling");
            var land = states["Land"].transitions.Single(t => t.destinationState == states["Idle"]);
            Assert.IsTrue(land.hasExitTime);
        }

        [Test]
        public void ImportingAgainKeepsAssetIdentities()
        {
            string[] paths = { $"{Target}/mini.asset", $"{Target}/mini.controller", $"{Target}/Clips/Walk.anim", $"{Target}/Data/Walk.asset" };
            var before = paths.Select(AssetDatabase.AssetPathToGUID).ToArray();
            var spriteIds = SpriteIds();
            CharacterBundleImporter.Import(Fixture, Target, allowDraft: true);
            CollectionAssert.AreEqual(before, paths.Select(AssetDatabase.AssetPathToGUID).ToArray());
            CollectionAssert.AreEqual(spriteIds, SpriteIds());
        }

        static long[] SpriteIds()
        {
            return AssetDatabase.LoadAllAssetRepresentationsAtPath($"{Target}/Bundle/clips/Walk/page_000.png").OfType<Sprite>()
                .OrderBy(s => s.name)
                .Select(s => AssetDatabase.TryGetGUIDAndLocalFileIdentifier(s, out _, out long id) ? id : 0)
                .ToArray();
        }
    }
}
