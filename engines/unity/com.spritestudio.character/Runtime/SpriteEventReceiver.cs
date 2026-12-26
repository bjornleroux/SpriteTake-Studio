using System;
using UnityEngine;

namespace SpriteStudio.Character
{
    /// <summary>Receives the animation events of imported clips (footsteps, takeoff, landing, grip...) on the
    /// GameObject with the Animator, for games that drive the Animator themselves instead of through
    /// SpriteCharacterController. Without a receiver Unity reports every event as having none.</summary>
    [DisallowMultipleComponent]
    public class SpriteEventReceiver : MonoBehaviour
    {
        [Tooltip("Name the other hand or foot while the sprite is mirrored (negative x scale or flipX).")]
        public bool mirrorAnatomy = true;

        /// <summary>Event name and anatomy, mirrored when the sprite faces the other way.</summary>
        public event Action<string, Anatomy> SpriteEvent;

        SpriteRenderer sprite;

        public void OnSpriteStudioEvent(AnimationEvent animationEvent)
        {
            if (sprite == null) sprite = GetComponent<SpriteRenderer>();
            var anatomy = (Anatomy)animationEvent.intParameter;
            bool mirrored = transform.lossyScale.x < 0f || (sprite != null && sprite.flipX);
            if (mirrorAnatomy && mirrored) anatomy = SpriteCharacterController.Mirror(anatomy);
            SpriteEvent?.Invoke(animationEvent.stringParameter, anatomy);
        }
    }
}
