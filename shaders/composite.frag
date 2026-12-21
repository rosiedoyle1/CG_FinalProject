#version 330 core

in vec2 vUv;
out vec4 fragmentColor;

uniform sampler2D uSceneTexture;
uniform sampler2D uAmbientOcclusionTexture;
uniform sampler2D uBloomTexture;
uniform float uBloomStrength;

void main()
{
    vec3 sceneColor = texture(uSceneTexture, vUv).rgb;
    float ambientVisibility = texture(uAmbientOcclusionTexture, vUv).r;
    vec3 bloom = texture(uBloomTexture, vUv).rgb;

    vec3 hdrColor = sceneColor * mix(0.55, 1.0, ambientVisibility)
                  + bloom * uBloomStrength;
    vec3 mappedColor = vec3(1.0) - exp(-hdrColor * 1.1);
    vec3 displayColor = pow(max(mappedColor, vec3(0.0)), vec3(1.0 / 2.2));
    fragmentColor = vec4(displayColor, 1.0);
}
