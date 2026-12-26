using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace SpriteStudio.Character.Samples
{
    /// <summary>Keyboard platformer movement feeding a SpriteCharacterController.
    /// Arrow keys or A/D move (hold Shift to run), Space jumps. The body moves by physics;
    /// the character only reports speed, ground contact and vertical speed to its Animator.</summary>
    [RequireComponent(typeof(Rigidbody2D))]
    [RequireComponent(typeof(SpriteCharacterController))]
    public class PlatformerMover : MonoBehaviour
    {
        public float walkSpeed = 1.2f;
        public float runSpeed = 3.5f;
        public float jumpSpeed = 5f;
        public LayerMask ground = ~0;
        public float groundProbe = 0.05f;

        Rigidbody2D body;
        SpriteCharacterController character;

        void Awake()
        {
            body = GetComponent<Rigidbody2D>();
            body.freezeRotation = true;
            character = GetComponent<SpriteCharacterController>();
        }

        void Update()
        {
            float axis = Axis();
            bool grounded = Physics2D.Raycast(transform.position + Vector3.up * groundProbe, Vector2.down, groundProbe * 2, ground);
            float speed = Mathf.Abs(axis) * (Running() ? runSpeed : walkSpeed);
            body.linearVelocity = new Vector2(Mathf.Sign(axis) * speed, body.linearVelocity.y);
            if (Mathf.Abs(axis) > 0.01f) character.Face(axis > 0);
            if (grounded && JumpPressed())
            {
                body.linearVelocity = new Vector2(body.linearVelocity.x, jumpSpeed);
                character.Trigger("jump");
            }
            character.SetSpeed(speed);
            character.SetGrounded(grounded);
            character.SetVerticalSpeed(body.linearVelocity.y);
        }

#if ENABLE_INPUT_SYSTEM
        static float Axis()
        {
            var keyboard = Keyboard.current;
            if (keyboard == null) return 0;
            return (keyboard.rightArrowKey.isPressed || keyboard.dKey.isPressed ? 1 : 0) - (keyboard.leftArrowKey.isPressed || keyboard.aKey.isPressed ? 1 : 0);
        }
        static bool Running() => Keyboard.current != null && Keyboard.current.shiftKey.isPressed;
        static bool JumpPressed() => Keyboard.current != null && Keyboard.current.spaceKey.wasPressedThisFrame;
#else
        static float Axis() => Input.GetAxisRaw("Horizontal");
        static bool Running() => Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);
        static bool JumpPressed() => Input.GetKeyDown(KeyCode.Space);
#endif
    }
}
