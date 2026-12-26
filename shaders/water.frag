#version 330 core
in vec3 vWorld; in vec2 vLocal; in vec4 vClip;
uniform sampler2D uReflection, uRefraction;
uniform vec3 uCameraPosition, uLightDirection, uFogColor;
uniform vec2 uCharacterPosition;
uniform float uTime, uSeed, uFogStart, uFogEnd;
uniform float uWalkAmount;
uniform mat3 uViewNormalMatrix;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragNormal;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

void main() {
    // Irregular puddle outline with a soft edge.
    float edge = length(vLocal) * 2.0 + (noise(vLocal * 5.0 + uSeed) - 0.5) * 0.45;
    float alpha = 1.0 - smoothstep(0.75, 0.95, edge);
    if (alpha <= 0.0) discard;

    // Ripples: two moving noise layers give a gently perturbed normal.
    vec2 p = vWorld.xz * 2.5;
    float t = uTime * 0.6;
    float hx = noise(p + vec2(t, 0.0)) - noise(p + vec2(t + 0.1, 0.0));
    float hz = noise(p.yx + vec2(0.0, t)) - noise(p.yx + vec2(0.0, t + 0.1));
    float characterDistance = length(vWorld.xz - uCharacterPosition);
    float footsteps = sin(characterDistance * 14.0 - uTime * 9.0)
        * exp(-characterDistance * 2.0) * clamp(uWalkAmount, 0.0, 1.0);
    vec3 normal = normalize(vec3(
        hx * 0.6 + footsteps * 0.25,
        1.0,
        hz * 0.6 + footsteps * 0.25));

    // Screen position of this fragment, nudged by the ripples.
    vec2 screen = vClip.xy / vClip.w * 0.5 + 0.5;
    vec2 wobble = normal.xz * 0.025;
    vec3 reflection = texture(uReflection, screen + wobble).rgb;
    vec3 refraction = texture(uRefraction, screen - wobble * 0.6).rgb * vec3(0.55, 0.6, 0.65);

    // Fresnel (Schlick): more reflection at grazing angles.
    vec3 toCamera = normalize(uCameraPosition - vWorld);
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(toCamera, normal), 0.0), 5.0);
    vec3 color = mix(refraction, reflection, clamp(fresnel + 0.25, 0.0, 1.0));

    // Sun glint on the ripples (bright enough to bloom).
    vec3 halfway = normalize(toCamera + normalize(uLightDirection));
    color += vec3(1.0, 0.85, 0.6) * pow(max(dot(normal, halfway), 0.0), 120.0) * 3.0;

    float fog = clamp((length(uCameraPosition - vWorld) - uFogStart)
                      / (uFogEnd - uFogStart), 0.0, 1.0);
    fragColor = vec4(mix(color, uFogColor, fog), alpha);
    fragNormal = vec4(normalize(uViewNormalMatrix * normal), 1.0);
}