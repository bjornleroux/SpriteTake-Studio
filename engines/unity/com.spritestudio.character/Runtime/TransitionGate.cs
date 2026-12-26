namespace SpriteStudio.Character
{
    /// <summary>Whether a clip may be left at a frame, and when it next may be. Pure: no Unity state.
    /// A window frame (where the clip reaches a hub) is always open; cancel_anywhere frames are open;
    /// committed one-shots open only at their end, where the Animator's exit time takes over.
    /// A clip that declares no windows and no policy for the frame says nothing about when it may be
    /// left, so it is open: older clips without hub annotations still change gait at once.</summary>
    public static class TransitionGate
    {
        public static bool IsOpen(ClipData clip, int frame)
        {
            if (clip == null) return true;
            var policy = clip.PolicyAt(frame);
            if (policy == InterruptPolicy.CancelAnywhere) return true;
            if (clip.windows.Count == 0 && policy == InterruptPolicy.Unspecified) return true;
            foreach (var window in clip.windows)
                if (window.frame == frame) return true;
            return false;
        }

        /// <summary>The next frame at or after <paramref name="frame"/> where the clip may be left;
        /// loops wrap to their first window. -1 when the clip has no window.</summary>
        public static int NextOpenFrame(ClipData clip, int frame)
        {
            if (clip == null) return frame;
            int best = -1, first = -1;
            foreach (var window in clip.windows)
            {
                if (first < 0 || window.frame < first) first = window.frame;
                if (window.frame >= frame && (best < 0 || window.frame < best)) best = window.frame;
            }
            if (clip.PolicyAt(frame) == InterruptPolicy.CancelAnywhere) return frame;
            return best >= 0 ? best : (clip.loop ? first : -1);
        }

        /// <summary>The side of the hub this frame's window reaches (a gait contact), for choosing
        /// the gait-change clip that starts from it.</summary>
        public static HubSide WindowSide(ClipData clip, int frame)
        {
            if (clip == null) return HubSide.None;
            foreach (var window in clip.windows)
                if (window.frame == frame) return window.side;
            return HubSide.None;
        }
    }
}
