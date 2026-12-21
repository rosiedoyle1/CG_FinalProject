#version 330 core

in vec2 vUv;
out vec4 fragmentColor;

uniform sampler2D uImage;
uniform vec2 uTexelSize;
uniform vec2 uDirection;
uniform bool uExtractHighlights;

void main()
{
    if (uExtractHighlights) {
        vec2 halfTexel = uTexelSize * 0.5;
        vec3 color = (
            texture(uImage, vUv + vec2(-halfTexel.x, -halfTexel.y)).rgb
          + texture(uImage, vUv + vec2( halfTexel.x, -halfTexel.y)).rgb
          + texture(uImage, vUv + vec2(-halfTexel.x,  halfTexel.y)).rgb
          + texture(uImage, vUv + vec2( halfTexel.x,  halfTexel.y)).rgb
        ) * 0.25;
        float brightness = max(color.r, max(color.g, color.b));
        float contribution = smoothstep(0.72, 1.35, brightness);
        fragmentColor = vec4(color * contribution, 1.0);
        return;
    }

    vec2 stepSize = uTexelSize * uDirection;
    vec3 blurred = texture(uImage, vUv).rgb * 0.40;
    blurred += texture(uImage, vUv + stepSize).rgb * 0.24;
    blurred += texture(uImage, vUv - stepSize).rgb * 0.24;
    blurred += texture(uImage, vUv + stepSize * 2.0).rgb * 0.06;
    blurred += texture(uImage, vUv - stepSize * 2.0).rgb * 0.06;
    fragmentColor = vec4(blurred, 1.0);
}
