#version 330 core

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
layout(location = 3) in uvec4 aJoints;
layout(location = 4) in vec4 aWeights;

uniform mat4 uModel;
uniform mat4 uViewProjection;
uniform mat4 uLightViewProjection;
uniform mat4 uBones[9];
uniform mat3 uNormalMatrix;
uniform bool uSkinned;

out vec3 vWorldPosition;
out vec3 vWorldNormal;
out vec2 vTexCoord;
out vec4 vLightPosition;

void main()
{
    mat4 skin = mat4(1.0);
    if (uSkinned) {
        skin = uBones[aJoints.x] * aWeights.x
             + uBones[aJoints.y] * aWeights.y
             + uBones[aJoints.z] * aWeights.z
             + uBones[aJoints.w] * aWeights.w;
    }

    vec4 localPosition = skin * vec4(aPosition, 1.0);
    vec4 worldPosition = uModel * localPosition;
    gl_Position = uViewProjection * worldPosition;

    vWorldPosition = worldPosition.xyz;
    vWorldNormal = normalize(uNormalMatrix * mat3(skin) * aNormal);
    vTexCoord = aTexCoord;
    vLightPosition = uLightViewProjection * worldPosition;
}
