#version 330 core

in vec2 vUv;
out vec4 fragmentColor;

uniform sampler2D uDepthTexture;
uniform sampler2D uNormalTexture;
uniform mat4 uInverseProjection;
uniform vec2 uFullResolutionTexelSize;
uniform float uProjectionScale;
uniform float uRadius;

vec3 reconstructViewPosition(vec2 uv, float depth)
{
    vec4 clipPosition = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vec4 viewPosition = uInverseProjection * clipPosition;
    return viewPosition.xyz / viewPosition.w;
}

void main()
{
    float depth = texture(uDepthTexture, vUv).r;
    if (depth >= 0.99999) {
        fragmentColor = vec4(1.0);
        return;
    }

    vec3 position = reconstructViewPosition(vUv, depth);
    vec3 normal = normalize(texture(uNormalTexture, vUv).xyz);
    const vec2 offsets[8] = vec2[8](
        vec2(1.0, 0.0), vec2(-1.0, 0.0),
        vec2(0.0, 1.0), vec2(0.0, -1.0),
        vec2(0.707, 0.707), vec2(-0.707, 0.707),
        vec2(0.707, -0.707), vec2(-0.707, -0.707));

    float pixelRadius = uRadius * uProjectionScale / max(-position.z, 0.1);
    float occlusion = 0.0;
    for (int i = 0; i < 8; ++i) {
        vec2 sampleUv = vUv
            + offsets[i] * pixelRadius * uFullResolutionTexelSize;
        float sampleDepth = texture(uDepthTexture, sampleUv).r;
        if (sampleDepth >= 0.99999) {
            continue;
        }

        vec3 samplePosition = reconstructViewPosition(sampleUv, sampleDepth);
        vec3 delta = samplePosition - position;
        float distanceToSample = length(delta);
        if (distanceToSample > 0.0001 && distanceToSample < uRadius) {
            float hemisphere = max(
                dot(normal, delta / distanceToSample) - 0.08, 0.0);
            float rangeWeight = 1.0 - distanceToSample / uRadius;
            occlusion += hemisphere * rangeWeight;
        }
    }

    float ambientVisibility = 1.0 - clamp(occlusion * 0.48, 0.0, 0.72);
    fragmentColor = vec4(ambientVisibility, ambientVisibility,
        ambientVisibility, 1.0);
}
