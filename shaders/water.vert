#version 330 core
layout(location = 0) in vec3 aPosition;
uniform mat4 uModel, uViewProjection;
out vec3 vWorld;
out vec2 vLocal;            // -0.5..0.5 across the puddle square
out vec4 vClip;
void main() {
    vec4 world = uModel * vec4(aPosition, 1.0);
    vWorld = world.xyz;
    vLocal = aPosition.xz;
    vClip = uViewProjection * world;
    gl_Position = vClip;
}