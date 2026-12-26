using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace SpriteStudio.Character.Tests
{
    public class TransitionGateTests
    {
        static ClipData Clip(bool loop, params (int start, int end, InterruptPolicy policy)[] ranges)
        {
            var clip = ScriptableObject.CreateInstance<ClipData>();
            clip.loop = loop;
            clip.frameTimes = new[] { 0f, .1f, .2f, .3f, .4f, .5f };
            clip.duration = .6f;
            clip.windows = new List<ExitWindow> { new() { frame = 1, hub = "WalkContactLeft", side = HubSide.Left },
                                                  new() { frame = 4, hub = "WalkContactRight", side = HubSide.Right } };
            foreach (var (start, end, policy) in ranges) clip.interrupts.Add(new InterruptRange { start = start, end = end, policy = policy });
            return clip;
        }

        [Test]
        public void WindowsOpenOnlyAtTheirFrames()
        {
            var clip = Clip(true, (0, 5, InterruptPolicy.WaitForWindow));
            Assert.IsFalse(TransitionGate.IsOpen(clip, 0));
            Assert.IsTrue(TransitionGate.IsOpen(clip, 1));
            Assert.AreEqual(HubSide.Right, TransitionGate.WindowSide(clip, 4));
            Assert.AreEqual(HubSide.None, TransitionGate.WindowSide(clip, 2));
        }

        [Test]
        public void NextOpenFrameWrapsForLoopsOnly()
        {
            Assert.AreEqual(4, TransitionGate.NextOpenFrame(Clip(true), 2));
            Assert.AreEqual(1, TransitionGate.NextOpenFrame(Clip(true), 5));
            Assert.AreEqual(-1, TransitionGate.NextOpenFrame(Clip(false), 5));
        }

        [Test]
        public void CancelAnywhereFramesAreAlwaysOpen()
        {
            var clip = Clip(false, (0, 2, InterruptPolicy.Committed), (3, 5, InterruptPolicy.CancelAnywhere));
            Assert.IsFalse(TransitionGate.IsOpen(clip, 2));
            Assert.IsTrue(TransitionGate.IsOpen(clip, 3));
            Assert.AreEqual(5, TransitionGate.NextOpenFrame(clip, 5));
        }

        [Test]
        public void FrameAtFollowsExactTimesAndWrapsLoops()
        {
            var clip = Clip(true);
            Assert.AreEqual(0, clip.FrameAt(0f));
            Assert.AreEqual(2, clip.FrameAt(.25f));
            Assert.AreEqual(5, clip.FrameAt(.59f));
            Assert.AreEqual(1, clip.FrameAt(.7f));
            clip.loop = false;
            Assert.AreEqual(5, clip.FrameAt(.7f));
        }

        [Test]
        public void ClipsWithoutWindowsOrPolicyAreOpen()
        {
            var clip = Clip(true);
            clip.windows.Clear();
            Assert.IsTrue(TransitionGate.IsOpen(clip, 2));
            clip.interrupts.Add(new InterruptRange { start = 0, end = 5, policy = InterruptPolicy.Committed });
            Assert.IsFalse(TransitionGate.IsOpen(clip, 2));
        }

        [Test]
        public void MirroringSwapsSides()
        {
            Assert.AreEqual(Anatomy.RightFoot, SpriteCharacterController.Mirror(Anatomy.LeftFoot));
            Assert.AreEqual(Anatomy.LeftHand, SpriteCharacterController.Mirror(Anatomy.RightHand));
            Assert.AreEqual(Anatomy.None, SpriteCharacterController.Mirror(Anatomy.None));
        }
    }
}
