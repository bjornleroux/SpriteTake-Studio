# Platformer 2D sample

1. Export a bundle from SpriteTake Studio (`export_character_bundle`, or
   `POST /api/game/profiles/{id}/bundle`) for a profile built with the
   `platformer_2d` controller template.
2. In Unity: **Tools > SpriteTake Studio > Import Character Bundle...** and pick the
   `.sscharacter` file. The character's assets land in
   `Assets/SpriteStudio/<character>/`.
3. Select the imported `<character>.asset` and choose
   **Tools > SpriteTake Studio > Add Character To Scene**.
4. Add a `Rigidbody2D`, a `CapsuleCollider2D` sized to the sprite, and
   `PlatformerMover` (this sample) to that GameObject. Put a floor with a
   `BoxCollider2D` under it.
5. Play: arrow keys or A/D walk, Shift runs, Space jumps.

The generated Animator controller starts gait changes only at a transition
window, from the foot their clip was drawn from, and hands over to the target
loop at the frame it was drawn to meet. `SpriteCharacterController` scales gait
playback to the body's speed so planted feet do not slide, mirrors the sprite
around its pivot for the other facing, and raises `SpriteEvent` for footsteps,
takeoff and landing.
