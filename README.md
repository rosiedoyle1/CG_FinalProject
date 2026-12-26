# CG Showcase — OpenGL 3.3

A compact C++17/OpenGL 3.3 scene combining the procedural city geometry and
texture work from Lab 2, the shader lighting and depth-map shadows from Lab 3,
and the joint hierarchy and skinning concepts from Lab 4. Procedural meshes
and textures are generated at runtime, while the included low-poly forest
models are loaded from `src/assets/trees`; no external lab assets are required.

## Features

- Textured low-poly buildings and ground, with directional diffuse/specular
  lighting and a 1024 x 1024 PCF shadow map.
- Half-resolution screen-space ambient occlusion and thresholded, blurred bloom
  are composited with the HDR scene in a lightweight post-processing pipeline.
- A glowing sun is positioned in the sky in the direction of the scene's
  directional light, opposite the cast-shadow direction; its emission feeds bloom.
- A walking character with a nine-joint hierarchy. Vertex joint indices and
  weights are evaluated in the vertex shader for GPU skinning.
- A top-right distance counter accumulates actual movement in 0.5 m steps.
- Procedurally scattered grass tufts, leaf clumps, and stones use the added
  models in `src/assets/trees`, with randomized scale and rotation. Trees and
  large stones block the character's movement.
- A line of glowing ground markers records the character's path in a 0.2 m-
  sampled ring buffer; distance fog fades city geometry into the sky color to
  soften streamed-chunk pop-in.
- Procedurally streamed city chunks and a player-centered ground surface let
  the character continue walking without reaching a world boundary.
- Third-person follow-camera controls and a live FPS counter in the
  window title.
- Lightweight geometry, one directional shadow pass, and a modest framebuffer
  size intended to keep rendering practical on entry-level GPUs.

## Build

Requirements: CMake 3.21+, a C++17 compiler, Git, and an OpenGL 3.3-capable
driver. CMake fetches pinned GLFW, GLM, and GLAD sources on the first configure.

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\cg_showcase.exe
```

For single-configuration generators, run `.\build\cg_showcase.exe`.

## Controls

- **W/S** — move the follow camera closer/farther
- **Q/E** — move the follow camera down/up; **Shift** — adjust faster
- **Up/Down** — move the character forward/back; **Left/Right** and **A/D** — turn
- The character moves relative to its facing direction; the walk cycle follows movement
- The camera stays directly behind the character while it turns
- **Mouse** — horizontal movement turns the character; vertical movement adjusts camera angle; **wheel** — adjust field of view
- **Space** — pause/resume animation
- **R** — reset camera; **Esc** — quit

