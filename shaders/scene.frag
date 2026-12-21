#version 330 core

in vec3 vWorldPosition;
in vec3 vWorldNormal;
in vec2 vTexCoord;
in vec4 vLightPosition;

layout(location = 0) out vec4 fragmentColor;
layout(location = 1) out vec4 viewNormalOutput;

uniform sampler2D uTexture;
uniform sampler2D uShadowMap;
uniform vec3 uCameraPosition;
uniform vec3 uLightDirection;
uniform mat3 uViewNormalMatrix;
uniform vec3 uTint;
uniform float uTextureTiling;
uniform vec2 uTextureOffset;
uniform float uEmissive;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

float shadowVisibility(vec3 normal, vec3 lightDirection)
{
    if (vLightPosition.w <= 0.0) {
        return 1.0;
    }

    vec3 projected = vLightPosition.xyz / vLightPosition.w;
    projected = projected * 0.5 + 0.5;
    if (projected.z > 1.0 || projected.z < 0.0
        || any(lessThan(projected.xy, vec2(0.0)))
        || any(greaterThan(projected.xy, vec2(1.0)))) {
        return 1.0;
    }

    float bias = max(0.0015 * (1.0 - dot(normal, lightDirection)), 0.00035);
    vec2 texelSize = 1.0 / vec2(textureSize(uShadowMap, 0));
    float visibility = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float closestDepth = texture(
                uShadowMap, projected.xy + vec2(x, y) * texelSize).r;
            visibility += projected.z - bias <= closestDepth ? 1.0 : 0.22;
        }
    }
    return visibility / 9.0;
}

void main()
{
    vec3 normal = normalize(vWorldNormal);
    viewNormalOutput = vec4(normalize(uViewNormalMatrix * normal), 1.0);
    vec3 lightDirection = normalize(uLightDirection);
    vec3 viewDirection = normalize(uCameraPosition - vWorldPosition);
    vec3 halfDirection = normalize(lightDirection + viewDirection);

    vec3 albedo = texture(
        uTexture, vTexCoord * uTextureTiling + uTextureOffset).rgb * uTint;
    float diffuse = max(dot(normal, lightDirection), 0.0);
    float specular = pow(max(dot(normal, halfDirection), 0.0), 32.0) * 0.18;
    float shadow = shadowVisibility(normal, lightDirection);
    vec3 lit = albedo * (0.25 + 0.75 * diffuse * shadow)
             + vec3(specular * shadow);
    lit += albedo * uEmissive;
    float fogAmount = smoothstep(
        uFogStart, uFogEnd, length(uCameraPosition - vWorldPosition));
    lit = mix(lit, uFogColor, fogAmount);

    fragmentColor = vec4(max(lit, vec3(0.0)), 1.0);
}
