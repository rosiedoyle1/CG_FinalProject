#version 330 core

layout(location = 0) in vec3 aPosition;
layout(location = 3) in uvec4 aJoints;
layout(location = 4) in vec4 aWeights;

uniform mat4 uModel;
uniform mat4 uLightViewProjection;
uniform mat4 uBones[9];
uniform bool uSkinned;

void main()
{
    mat4 skin = mat4(1.0);
    if (uSkinned) {
        skin = uBones[aJoints.x] * aWeights.x
             + uBones[aJoints.y] * aWeights.y
             + uBones[aJoints.z] * aWeights.z
             + uBones[aJoints.w] * aWeights.w;
    }
    gl_Position = uLightViewProjection * uModel * skin * vec4(aPosition, 1.0);
}
