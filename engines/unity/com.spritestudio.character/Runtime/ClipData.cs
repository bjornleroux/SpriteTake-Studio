using System;
using System.Collections.Generic;
using UnityEngine;

namespace SpriteStudio.Character
{
    public enum InterruptPolicy { Unspecified, Committed, WaitForWindow, CancelAnywhere }

    public enum Anatomy { None, LeftFoot, RightFoot, LeftHand, RightHand }

    [Serializable]
    public struct SpriteEventData
    {
        public string name;
        public int frame;
        public float time;
        public Anatomy anatomy;
    }

    [Serializable]
    public struct ExitWindow
    {
        public int frame;
        public string hub;
        public HubSide side;
    }

    public enum HubSide { None, Left, Right }

    [Serializable]
    public struct InterruptRange
    {
        public int start;
        public int end;
        public InterruptPolicy policy;
    }

    [Serializable]
    public struct Handover
    {
        public bool present;
        public string clip;   // neighbouring loop's clip name
        public int loopFrame; // that loop's frame at the hub
        public int loopFrameCount;
        public string hub;
    }

    /// <summary>One imported clip: timing, events, windows, interrupt policy, hand-overs and speed.
    /// Frame numbers are the bundle's output frames (0-based); times are seconds from the clip start.</summary>
    public class ClipData : ScriptableObject
    {
        public string clipName;
        public string state;
        public string transition;
        public string kind; // loop, one_shot, hold, gait_change
        public HubSide side;
        public bool loop;
        public AnimationClip clip;
        public float fps = 24;
        public float duration;
        public float[] frameTimes = Array.Empty<float>();
        public float pixelsPerUnit;
        public float groundY;
        public List<SpriteEventData> events = new();
        public List<ExitWindow> windows = new();
        public List<InterruptRange> interrupts = new();
        public Handover entry;
        public Handover exit;
        /// <summary>Ground speed the drawing implies, metres per second (gait loops); 0 when unknown.</summary>
        public float drawnGroundSpeed;
        /// <summary>Root travel into each frame from the one before, metres (x along the authored facing, y up);
        /// NaN where the step was not measured (no planted foot).</summary>
        public Vector2[] rootStepMetres = Array.Empty<Vector2>();
        /// <summary>The visible figure per frame in metres: x from the pivot, y up from the ground line
        /// (yMin is how high the lowest pixel is). NaN for an empty frame.</summary>
        public Rect[] figureMetres = Array.Empty<Rect>();
        /// <summary>Camera travel per frame relative to frame 0 not already drawn into the pixels, metres
        /// (x along the authored facing, y up). Zero for a fixed camera.</summary>
        public Vector2[] cameraMetres = Array.Empty<Vector2>();
        public string validationStatus;

        public int FrameCount => frameTimes.Length;

        /// <summary>The frame showing at a time in seconds (loops wrap).</summary>
        public int FrameAt(float seconds)
        {
            if (frameTimes.Length == 0) return 0;
            if (loop && duration > 0) seconds = Mathf.Repeat(seconds, duration);
            int low = 0, high = frameTimes.Length - 1;
            while (low < high)
            {
                int mid = (low + high + 1) / 2;
                if (frameTimes[mid] <= seconds + 1e-5f) low = mid; else high = mid - 1;
            }
            return low;
        }

        public InterruptPolicy PolicyAt(int frame)
        {
            foreach (var range in interrupts)
                if (frame >= range.start && frame <= range.end) return range.policy;
            return InterruptPolicy.Unspecified;
        }
    }
}
