#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

// stb_image (public domain, one header) loads the character skin PNG. Put
// stb_image.h next to main.cpp. Without it the built-in skin is used.
#if __has_include("stb_image.h")
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"
#define CG_HAS_STB_IMAGE 1
#else
#define CG_HAS_STB_IMAGE 0
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef CG_SHADER_DIR
#define CG_SHADER_DIR "shaders"
#endif

// Optional: add  target_compile_definitions(cg_showcase PRIVATE
// CG_ASSET_DIR="${CMAKE_SOURCE_DIR}/assets")  to CMakeLists.txt. Without it the
// program looks for an "assets" folder next to main.cpp (src/assets), or in the
// project folder or working directory.
#ifndef CG_ASSET_DIR
#define CG_ASSET_DIR ""
#endif

namespace {

constexpr int kWindowWidth = 1280;
constexpr int kWindowHeight = 720;
constexpr int kShadowSize = 1024;
constexpr int kBoneCount = 9;
constexpr std::int64_t kForestChunkSize = 24;
constexpr int kForestChunkRadius = 3;
constexpr float kGroundSize = 512.0f;
constexpr float kGroundTextureTiling = 352.0f;
constexpr float kPi = 3.14159265359f;
// Forest layout: each 24 m chunk is split into a 4x4 grid of 6 m cells; a cell
// gets a tree with this probability, jittered inside the cell.
constexpr int kTreeCellsPerChunk = 4;
constexpr float kTreeDensity = 0.7f;
constexpr float kTreeMinHeight = 3.5f;
constexpr float kTreeMaxHeight = 6.5f;
constexpr float kTreeClearRadius = 3.0f;   // keep the spawn point clear
constexpr float kCharacterCollisionRadius = 0.36f;
constexpr int kGrassModelCount = 4;
constexpr int kLargeStoneModelIndex = kGrassModelCount;
constexpr float kTreeDrawDistance = 70.0f;  // fog hides everything past ~60 m
constexpr float kTreeShadowDistance = 30.0f; // shadow map covers +-21 m
// Puddles: up to kMaxPuddlesPerChunk per chunk, in clearings between trees.
// They show a planar reflection of the scene and refract the ground below.
constexpr int kMaxPuddlesPerChunk = 2;
constexpr float kPuddleMinRadius = 1.0f;
constexpr float kPuddleMaxRadius = 2.4f;
constexpr float kPuddleHeight = 0.012f;      // just above the ground surface
constexpr float kPuddleDrawDistance = 60.0f;
constexpr float kReflectionDistance = 45.0f; // render the reflection only if a puddle is this close
// The trail traces the full path from the starting point to the character.
// A point is recorded every kTrailSpacing metres; points on straight stretches
// are merged, so a long straight walk costs only a few vertices.
constexpr float kTrailSpacing = 0.15f;
constexpr float kTrailHalfWidth = 0.14f;
constexpr float kTrailStraightness = 0.9995f;

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
    std::array<std::uint32_t, 4> joints{};
    glm::vec4 weights{1.0f, 0.0f, 0.0f, 0.0f};
};

struct GpuMesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLsizei indexCount = 0;
};

struct SceneObject {
    glm::vec3 position;
    glm::vec3 scale;
    glm::vec3 tint;
    float textureTiling = 1.0f;
    int texture = 0;
    // Trees: index into gTreeModels (-1 = draw as a box) and the transform
    // that places the model. position/scale above stay a bounding box, which
    // the camera collision uses.
    int model = -1;
    glm::mat4 modelTransform{1.0f};
    float collisionRadius = 0.0f;
};

// A model loaded from an .obj file: one mesh per material, each drawn with
// that material's colour (Kenney models use colours, not image textures).
struct ModelPart {
    GpuMesh mesh;
    glm::vec3 color{0.6f};
};

struct Model {
    std::vector<ModelPart> parts;
    glm::vec3 boundsMin{std::numeric_limits<float>::max()};
    glm::vec3 boundsMax{std::numeric_limits<float>::lowest()};
};

struct Puddle {
    glm::vec2 center;
    float radius = 1.0f;
    float seed = 0.0f;      // varies the outline shape per puddle
};

// Shader program for the puddles (shaders/water.vert + water.frag).
struct WaterProgram {
    GLuint id = 0;
    GLint model = -1;
    GLint viewProjection = -1;
    GLint reflection = -1;
    GLint refraction = -1;
    GLint cameraPosition = -1;
    GLint lightDirection = -1;
    GLint viewNormalMatrix = -1;
    GLint fogColor = -1;
    GLint fogStart = -1;
    GLint fogEnd = -1;
    GLint time = -1;
    GLint seed = -1;
    GLint characterPosition = -1;
    GLint walkAmount = -1;
};

struct Hud {
    GLuint program = 0;
    GLuint vao = 0;
    GLuint vbo = 0;
    GLint color = -1;
};

struct TrailHistory {
    std::vector<glm::vec2> points;      // every recorded point, never removed
    float distanceSinceSample = 0.0f;
    glm::vec2 lastCharacterPosition{0.0f};
    bool initialized = false;
    std::size_t dirtyFrom = 0;          // first point whose vertices changed
    std::size_t gpuCapacity = 0;        // points the GPU buffers can hold
};

struct Camera {
    float pitch = -12.0f;
    float fov = 55.0f;
    float distance = 6.0f;

    glm::vec3 front(float yaw) const
    {
        const float yawRadians = glm::radians(yaw);
        const float pitchRadians = glm::radians(pitch);
        return glm::normalize(glm::vec3(
            std::cos(yawRadians) * std::cos(pitchRadians),
            std::sin(pitchRadians),
            std::sin(yawRadians) * std::cos(pitchRadians)));
    }
};

struct Program {
    GLuint id = 0;
    GLint model = -1;
    GLint viewProjection = -1;
    GLint lightViewProjection = -1;
    GLint bones = -1;
    GLint normalMatrix = -1;
    GLint skinned = -1;
    GLint texture = -1;
    GLint shadowMap = -1;
    GLint cameraPosition = -1;
    GLint lightDirection = -1;
    GLint viewNormalMatrix = -1;
    GLint tint = -1;
    GLint tiling = -1;
    GLint textureOffset = -1;
    GLint emissive = -1;
    GLint fogColor = -1;
    GLint fogStart = -1;
    GLint fogEnd = -1;
};

struct PostProcessing {
    GLuint sceneFramebuffer = 0;
    GLuint sceneColor = 0;
    GLuint sceneNormal = 0;
    GLuint sceneDepth = 0;
    GLuint aoFramebuffer = 0;
    GLuint aoTexture = 0;
    GLuint bloomFramebuffer = 0;
    GLuint bloomTexture = 0;
    std::array<GLuint, 2> blurFramebuffers{};
    std::array<GLuint, 2> blurTextures{};
    GLuint fullscreenVao = 0;
    GLuint aoProgram = 0;
    GLuint bloomProgram = 0;
    GLuint compositeProgram = 0;
    GLint aoDepth = -1;
    GLint aoNormal = -1;
    GLint aoInverseProjection = -1;
    GLint aoFullResolutionTexelSize = -1;
    GLint aoProjectionScale = -1;
    GLint aoRadius = -1;
    GLint bloomImage = -1;
    GLint bloomTexelSize = -1;
    GLint bloomDirection = -1;
    GLint bloomExtractHighlights = -1;
    GLint compositeScene = -1;
    GLint compositeAo = -1;
    GLint compositeBloom = -1;
    GLint bloomStrength = -1;
    int width = 0;
    int height = 0;
    int halfWidth = 0;
    int halfHeight = 0;
    // Puddles: the scene mirrored in the ground plane (half resolution), and
    // a copy of the scene colour for refraction.
    GLuint reflectionFramebuffer = 0;
    GLuint reflectionColor = 0;
    GLuint reflectionDepth = 0;
    GLuint refractionFramebuffer = 0;
    GLuint refractionColor = 0;
};

GLFWwindow* gWindow = nullptr;
Camera gCamera;
GpuMesh gCube;
GpuMesh gCharacter;
GpuMesh gSun;
GpuMesh gTrailMesh;
std::vector<Vertex> gTrailVertices;
GLsizei gTrailIndexCount = 0;
TrailHistory gTrail;
// Bind-pose copy of the character's vertices. The character is skinned on
// the CPU each frame from these, so it draws through the same (working)
// unskinned shader path as the trees and ground.
std::vector<Vertex> gCharacterBindVertices;
std::vector<Vertex> gCharacterPosedVertices;
Program gSceneProgram;
Program gDepthProgram;
PostProcessing gPost;
GLuint gGroundTexture = 0;
GLuint gWallTexture = 0;
GLuint gSunTexture = 0;
// Character skin in the standard Minecraft layout (64x64, or legacy 64x32).
GLuint gSkinTexture = 0;
glm::vec2 gSkinSize{64.0f, 64.0f};
GLuint gShadowFramebuffer = 0;
GLuint gShadowTexture = 0;
std::vector<SceneObject> gTrees;
std::vector<Model> gTreeModels;
std::vector<SceneObject> gForestProps;
std::vector<Model> gForestPropModels;
std::vector<Puddle> gPuddles;
WaterProgram gWaterProgram;
GpuMesh gPuddleQuad;
float gWaterTime = 0.0f;
Hud gHud;
double gDistanceTravelled = 0.0;
int gFramebufferWidth = kWindowWidth;
int gFramebufferHeight = kWindowHeight;
bool gFirstMouse = true;
bool gAnimating = true;
glm::vec2 gCharacterPosition{0.0f, 0.0f};
float gCharacterYaw = 0.0f;
float gCharacterPhase = 0.0f;
float gCharacterWalkAmount = 0.0f;
std::int64_t gLoadedChunkX = 0;
std::int64_t gLoadedChunkZ = 0;
bool gForestChunksInitialized = false;
float gCameraCurrentDistance = -1.0f;
double gLastMouseX = kWindowWidth * 0.5;
double gLastMouseY = kWindowHeight * 0.5;

glm::vec3 sunDirection()
{
    return glm::normalize(glm::vec3(0.40f, 0.30f, -0.86f));
}

std::string readTextFile(const std::string& path)
{
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open shader: " + path);
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

GLuint compileShader(GLenum type, const std::string& source, const char* label)
{
    const GLuint shader = glCreateShader(type);
    const char* text = source.c_str();
    glShaderSource(shader, 1, &text, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (success == GL_FALSE) {
        GLint logLength = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLength);
        std::string log(static_cast<std::size_t>(std::max(logLength, 1)), '\0');
        glGetShaderInfoLog(shader, logLength, nullptr, log.data());
        glDeleteShader(shader);
        throw std::runtime_error(std::string("Shader compile failed (")
            + label + "):\n" + log);
    }
    return shader;
}

GLuint makeProgram(const std::string& vertexPath, const std::string& fragmentPath)
{
    const GLuint vertex = compileShader(
        GL_VERTEX_SHADER, readTextFile(vertexPath), vertexPath.c_str());
    const GLuint fragment = compileShader(
        GL_FRAGMENT_SHADER, readTextFile(fragmentPath), fragmentPath.c_str());
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint success = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (success == GL_FALSE) {
        GLint logLength = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &logLength);
        std::string log(static_cast<std::size_t>(std::max(logLength, 1)), '\0');
        glGetProgramInfoLog(program, logLength, nullptr, log.data());
        glDeleteProgram(program);
        throw std::runtime_error("Shader link failed:\n" + log);
    }
    return program;
}

GLint uniform(GLuint program, const char* name)
{
    const GLint location = glGetUniformLocation(program, name);
    if (location < 0) {
        throw std::runtime_error(std::string("Required shader uniform missing: ") + name);
    }
    return location;
}

Program createSceneProgram()
{
    Program program;
    program.id = makeProgram(
        std::string(CG_SHADER_DIR) + "/scene.vert",
        std::string(CG_SHADER_DIR) + "/scene.frag");
    program.model = uniform(program.id, "uModel");
    program.viewProjection = uniform(program.id, "uViewProjection");
    program.lightViewProjection = uniform(program.id, "uLightViewProjection");
    program.bones = uniform(program.id, "uBones[0]");
    program.normalMatrix = uniform(program.id, "uNormalMatrix");
    program.skinned = uniform(program.id, "uSkinned");
    program.texture = uniform(program.id, "uTexture");
    program.shadowMap = uniform(program.id, "uShadowMap");
    program.cameraPosition = uniform(program.id, "uCameraPosition");
    program.lightDirection = uniform(program.id, "uLightDirection");
    program.viewNormalMatrix = uniform(program.id, "uViewNormalMatrix");
    program.tint = uniform(program.id, "uTint");
    program.tiling = uniform(program.id, "uTextureTiling");
    program.textureOffset = uniform(program.id, "uTextureOffset");
    program.emissive = uniform(program.id, "uEmissive");
    program.fogColor = uniform(program.id, "uFogColor");
    program.fogStart = uniform(program.id, "uFogStart");
    program.fogEnd = uniform(program.id, "uFogEnd");
    return program;
}

Program createDepthProgram()
{
    Program program;
    program.id = makeProgram(
        std::string(CG_SHADER_DIR) + "/depth.vert",
        std::string(CG_SHADER_DIR) + "/depth.frag");
    program.model = uniform(program.id, "uModel");
    program.lightViewProjection = uniform(program.id, "uLightViewProjection");
    program.bones = uniform(program.id, "uBones[0]");
    program.skinned = uniform(program.id, "uSkinned");
    return program;
}

WaterProgram createWaterProgram()
{
    WaterProgram program;
    program.id = makeProgram(
        std::string(CG_SHADER_DIR) + "/water.vert",
        std::string(CG_SHADER_DIR) + "/water.frag");
    program.model = uniform(program.id, "uModel");
    program.viewProjection = uniform(program.id, "uViewProjection");
    program.reflection = uniform(program.id, "uReflection");
    program.refraction = uniform(program.id, "uRefraction");
    program.cameraPosition = uniform(program.id, "uCameraPosition");
    program.lightDirection = uniform(program.id, "uLightDirection");
    program.viewNormalMatrix = uniform(program.id, "uViewNormalMatrix");
    program.fogColor = uniform(program.id, "uFogColor");
    program.fogStart = uniform(program.id, "uFogStart");
    program.fogEnd = uniform(program.id, "uFogEnd");
    program.time = uniform(program.id, "uTime");
    program.seed = uniform(program.id, "uSeed");
    program.characterPosition = uniform(program.id, "uCharacterPosition");
    program.walkAmount = uniform(program.id, "uWalkAmount");
    return program;
}

void createHudResources()
{
    gHud.program = makeProgram(
        std::string(CG_SHADER_DIR) + "/hud.vert",
        std::string(CG_SHADER_DIR) + "/hud.frag");
    gHud.color = uniform(gHud.program, "uColor");
    glGenVertexArrays(1, &gHud.vao);
    glGenBuffers(1, &gHud.vbo);
    glBindVertexArray(gHud.vao);
    glBindBuffer(GL_ARRAY_BUFFER, gHud.vbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(glm::vec2), nullptr);
}

void checkFramebuffer(const char* label)
{
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error(std::string("Could not create ") + label + ".");
    }
}

void allocateTexture(GLuint texture, GLenum internalFormat, GLenum format,
    GLenum type, int width, int height, GLint filter)
{
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(internalFormat),
        width, height, 0, format, type, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
        filter == GL_NEAREST ? GL_NEAREST : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void resizePostProcessingTargets(int width, int height)
{
    gPost.width = std::max(width, 1);
    gPost.height = std::max(height, 1);
    gPost.halfWidth = std::max((gPost.width + 1) / 2, 1);
    gPost.halfHeight = std::max((gPost.height + 1) / 2, 1);

    allocateTexture(gPost.sceneColor, GL_RGBA16F, GL_RGBA, GL_FLOAT,
        gPost.width, gPost.height, GL_LINEAR);
    allocateTexture(gPost.sceneNormal, GL_RGBA16F, GL_RGBA, GL_FLOAT,
        gPost.width, gPost.height, GL_NEAREST);
    allocateTexture(gPost.sceneDepth, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT,
        GL_UNSIGNED_INT, gPost.width, gPost.height, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, gPost.sceneFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D, gPost.sceneColor, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1,
        GL_TEXTURE_2D, gPost.sceneNormal, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
        GL_TEXTURE_2D, gPost.sceneDepth, 0);
    const GLenum sceneAttachments[] = {
        GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, sceneAttachments);
    checkFramebuffer("the scene framebuffer");

    allocateTexture(gPost.aoTexture, GL_R8, GL_RED, GL_UNSIGNED_BYTE,
        gPost.halfWidth, gPost.halfHeight, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, gPost.aoFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D, gPost.aoTexture, 0);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    checkFramebuffer("the ambient-occlusion framebuffer");

    allocateTexture(gPost.bloomTexture, GL_RGBA16F, GL_RGBA, GL_FLOAT,
        gPost.halfWidth, gPost.halfHeight, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, gPost.bloomFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D, gPost.bloomTexture, 0);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    checkFramebuffer("the bloom framebuffer");

    for (std::size_t i = 0; i < gPost.blurTextures.size(); ++i) {
        allocateTexture(gPost.blurTextures[i], GL_RGBA16F, GL_RGBA, GL_FLOAT,
            gPost.halfWidth, gPost.halfHeight, GL_LINEAR);
        glBindFramebuffer(GL_FRAMEBUFFER, gPost.blurFramebuffers[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
            GL_TEXTURE_2D, gPost.blurTextures[i], 0);
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        checkFramebuffer("a bloom blur framebuffer");
    }
    allocateTexture(gPost.reflectionColor, GL_RGBA16F, GL_RGBA, GL_FLOAT,
        gPost.halfWidth, gPost.halfHeight, GL_LINEAR);
    allocateTexture(gPost.reflectionDepth, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT,
        GL_UNSIGNED_INT, gPost.halfWidth, gPost.halfHeight, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, gPost.reflectionFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D, gPost.reflectionColor, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
        GL_TEXTURE_2D, gPost.reflectionDepth, 0);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    checkFramebuffer("the puddle reflection framebuffer");

    allocateTexture(gPost.refractionColor, GL_RGBA16F, GL_RGBA, GL_FLOAT,
        gPost.width, gPost.height, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, gPost.refractionFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
        GL_TEXTURE_2D, gPost.refractionColor, 0);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    checkFramebuffer("the puddle refraction framebuffer");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void createPostProcessingResources()
{
    gPost.aoProgram = makeProgram(
        std::string(CG_SHADER_DIR) + "/fullscreen.vert",
        std::string(CG_SHADER_DIR) + "/ssao.frag");
    gPost.aoDepth = uniform(gPost.aoProgram, "uDepthTexture");
    gPost.aoNormal = uniform(gPost.aoProgram, "uNormalTexture");
    gPost.aoInverseProjection = uniform(gPost.aoProgram, "uInverseProjection");
    gPost.aoFullResolutionTexelSize =
        uniform(gPost.aoProgram, "uFullResolutionTexelSize");
    gPost.aoProjectionScale = uniform(gPost.aoProgram, "uProjectionScale");
    gPost.aoRadius = uniform(gPost.aoProgram, "uRadius");

    gPost.bloomProgram = makeProgram(
        std::string(CG_SHADER_DIR) + "/fullscreen.vert",
        std::string(CG_SHADER_DIR) + "/bloom.frag");
    gPost.bloomImage = uniform(gPost.bloomProgram, "uImage");
    gPost.bloomTexelSize = uniform(gPost.bloomProgram, "uTexelSize");
    gPost.bloomDirection = uniform(gPost.bloomProgram, "uDirection");
    gPost.bloomExtractHighlights =
        uniform(gPost.bloomProgram, "uExtractHighlights");

    gPost.compositeProgram = makeProgram(
        std::string(CG_SHADER_DIR) + "/fullscreen.vert",
        std::string(CG_SHADER_DIR) + "/composite.frag");
    gPost.compositeScene = uniform(gPost.compositeProgram, "uSceneTexture");
    gPost.compositeAo = uniform(gPost.compositeProgram, "uAmbientOcclusionTexture");
    gPost.compositeBloom = uniform(gPost.compositeProgram, "uBloomTexture");
    gPost.bloomStrength = uniform(gPost.compositeProgram, "uBloomStrength");

    glGenVertexArrays(1, &gPost.fullscreenVao);
    glGenFramebuffers(1, &gPost.sceneFramebuffer);
    glGenFramebuffers(1, &gPost.aoFramebuffer);
    glGenFramebuffers(1, &gPost.bloomFramebuffer);
    glGenFramebuffers(static_cast<GLsizei>(gPost.blurFramebuffers.size()),
        gPost.blurFramebuffers.data());
    glGenTextures(1, &gPost.sceneColor);
    glGenTextures(1, &gPost.sceneNormal);
    glGenTextures(1, &gPost.sceneDepth);
    glGenTextures(1, &gPost.aoTexture);
    glGenTextures(1, &gPost.bloomTexture);
    glGenTextures(static_cast<GLsizei>(gPost.blurTextures.size()),
        gPost.blurTextures.data());
    glGenFramebuffers(1, &gPost.reflectionFramebuffer);
    glGenFramebuffers(1, &gPost.refractionFramebuffer);
    glGenTextures(1, &gPost.reflectionColor);
    glGenTextures(1, &gPost.reflectionDepth);
    glGenTextures(1, &gPost.refractionColor);
    resizePostProcessingTargets(gFramebufferWidth, gFramebufferHeight);
}

void appendBox(std::vector<Vertex>& vertices, std::vector<std::uint32_t>& indices,
    const glm::vec3& center, const glm::vec3& size, std::uint32_t joint)
{
    const std::array<glm::vec3, 6> normals{
        glm::vec3(0, 0, 1), glm::vec3(0, 0, -1),
        glm::vec3(1, 0, 0), glm::vec3(-1, 0, 0),
        glm::vec3(0, 1, 0), glm::vec3(0, -1, 0)};
    const std::array<std::array<glm::vec3, 4>, 6> faces{{
        {{{-0.5f, -0.5f,  0.5f}, { 0.5f, -0.5f,  0.5f},
          { 0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f,  0.5f}}},
        {{{ 0.5f, -0.5f, -0.5f}, {-0.5f, -0.5f, -0.5f},
          {-0.5f,  0.5f, -0.5f}, { 0.5f,  0.5f, -0.5f}}},
        {{{ 0.5f, -0.5f,  0.5f}, { 0.5f, -0.5f, -0.5f},
          { 0.5f,  0.5f, -0.5f}, { 0.5f,  0.5f,  0.5f}}},
        {{{-0.5f, -0.5f, -0.5f}, {-0.5f, -0.5f,  0.5f},
          {-0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f, -0.5f}}},
        {{{-0.5f,  0.5f,  0.5f}, { 0.5f,  0.5f,  0.5f},
          { 0.5f,  0.5f, -0.5f}, {-0.5f,  0.5f, -0.5f}}},
        {{{-0.5f, -0.5f, -0.5f}, { 0.5f, -0.5f, -0.5f},
          { 0.5f, -0.5f,  0.5f}, {-0.5f, -0.5f,  0.5f}}}
    }};
    const std::array<glm::vec2, 4> uvs{
        glm::vec2(0, 0), glm::vec2(1, 0),
        glm::vec2(1, 1), glm::vec2(0, 1)};

    for (std::size_t face = 0; face < faces.size(); ++face) {
        const std::uint32_t base = static_cast<std::uint32_t>(vertices.size());
        for (std::size_t corner = 0; corner < 4; ++corner) {
            Vertex vertex;
            vertex.position = center + faces[face][corner] * size;
            vertex.normal = normals[face];
            vertex.uv = uvs[corner];
            vertex.joints = {joint, 0, 0, 0};
            vertex.weights = {1, 0, 0, 0};
            vertices.push_back(vertex);
        }
        indices.insert(indices.end(), {
            base, base + 1, base + 2, base, base + 2, base + 3});
    }
}

void uploadMesh(GpuMesh& mesh, const std::vector<Vertex>& vertices,
    const std::vector<std::uint32_t>& indices)
{
    mesh.indexCount = static_cast<GLsizei>(indices.size());
    glGenVertexArrays(1, &mesh.vao);
    glGenBuffers(1, &mesh.vbo);
    glGenBuffers(1, &mesh.ebo);
    glBindVertexArray(mesh.vao);
    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo);
    glBufferData(GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
        vertices.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(indices.size() * sizeof(std::uint32_t)),
        indices.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        reinterpret_cast<void*>(offsetof(Vertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        reinterpret_cast<void*>(offsetof(Vertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        reinterpret_cast<void*>(offsetof(Vertex, uv)));
    glEnableVertexAttribArray(3);
    glVertexAttribIPointer(3, 4, GL_UNSIGNED_INT, sizeof(Vertex),
        reinterpret_cast<void*>(offsetof(Vertex, joints)));
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex),
        reinterpret_cast<void*>(offsetof(Vertex, weights)));
    glBindVertexArray(0);
}

void createTrailMesh()
{
    // Starts empty; ensureTrailCapacity grows the buffers as the path gets longer.
    uploadMesh(gTrailMesh, {}, {});
}

// ---------------------------------------------------------------------------
// Character skin mapping
// ---------------------------------------------------------------------------
// Pixel rectangles (x0, y0, x1, y1), measured from the top-left of the skin
// image, for the six faces in appendBox's order: +Z (back), -Z (front),
// +X (character's right), -X (character's left), +Y (top), -Y (bottom).
// The character faces -Z, so its right-hand side is +X.
using SkinRects = std::array<glm::vec4, 6>;

// Standard skin layout for a box of w x h x d pixels whose net starts at
// (u, v). rowStart/rowEnd select a horizontal slice of the side faces, which
// is how one 12-pixel limb is split across the upper and lower boxes.
SkinRects skinNet(float u, float v, float w, float h, float d,
    float rowStart = 0.0f, float rowEnd = -1.0f)
{
    if (rowEnd < 0.0f) {
        rowEnd = h;
    }
    const float top = v + d + rowStart;
    const float bottom = v + d + rowEnd;
    return {{
        {u + d + w + d, top, u + d + w + d + w, bottom},   // back
        {u + d, top, u + d + w, bottom},                   // front
        {u, top, u + d, bottom},                           // right side
        {u + d + w, top, u + d + w + d, bottom},           // left side
        {u + d, v, u + d + w, v + d},                      // top
        {u + d + w, v, u + d + w + w, v + d}               // bottom
    }};
}

// Same as appendBox, but each face shows its own rectangle of the skin.
// UVs are worked out from each face's "right" and "up" directions as seen
// from outside the box, so nothing appears mirrored.
void appendSkinnedBox(std::vector<Vertex>& vertices,
    std::vector<std::uint32_t>& indices, const glm::vec3& center,
    const glm::vec3& size, std::uint32_t joint, const SkinRects& rects)
{
    const std::size_t first = vertices.size();
    appendBox(vertices, indices, center, size, joint);
    const std::array<glm::vec3, 6> rights{
        glm::vec3(1, 0, 0), glm::vec3(-1, 0, 0),
        glm::vec3(0, 0, -1), glm::vec3(0, 0, 1),
        glm::vec3(-1, 0, 0), glm::vec3(-1, 0, 0)};
    const std::array<glm::vec3, 6> ups{
        glm::vec3(0, 1, 0), glm::vec3(0, 1, 0),
        glm::vec3(0, 1, 0), glm::vec3(0, 1, 0),
        glm::vec3(0, 0, 1), glm::vec3(0, 0, -1)};
    constexpr float inset = 0.02f;   // keeps nearest sampling off the edges
    for (std::size_t face = 0; face < 6; ++face) {
        const glm::vec4 r = rects[face];
        for (std::size_t corner = 0; corner < 4; ++corner) {
            Vertex& vertex = vertices[first + face * 4 + corner];
            const glm::vec3 local = (vertex.position - center) / size;  // -0.5..0.5
            const float s = glm::dot(local, rights[face]) + 0.5f;
            const float t = glm::dot(local, ups[face]) + 0.5f;
            const float x = glm::mix(r.x + inset, r.z - inset, s);
            const float y = glm::mix(r.w - inset, r.y + inset, t);  // image y grows downwards
            vertex.uv = {x / gSkinSize.x, y / gSkinSize.y};
        }
    }
}

void createMeshes()
{
    std::vector<Vertex> cubeVertices;
    std::vector<std::uint32_t> cubeIndices;
    appendBox(cubeVertices, cubeIndices, glm::vec3(0), glm::vec3(1), 0);
    uploadMesh(gCube, cubeVertices, cubeIndices);

    constexpr std::uint32_t sunSectors = 16;
    constexpr std::uint32_t sunStacks = 8;
    std::vector<Vertex> sunVertices;
    std::vector<std::uint32_t> sunIndices;
    for (std::uint32_t stack = 0; stack <= sunStacks; ++stack) {
        const float v = static_cast<float>(stack) / sunStacks;
        const float phi = v * kPi;
        for (std::uint32_t sector = 0; sector <= sunSectors; ++sector) {
            const float u = static_cast<float>(sector) / sunSectors;
            const float theta = u * 2.0f * kPi;
            Vertex vertex;
            vertex.position = glm::vec3(
                std::sin(phi) * std::cos(theta),
                std::cos(phi),
                std::sin(phi) * std::sin(theta));
            vertex.normal = vertex.position;
            vertex.uv = {u, v};
            sunVertices.push_back(vertex);
        }
    }
    for (std::uint32_t stack = 0; stack < sunStacks; ++stack) {
        for (std::uint32_t sector = 0; sector < sunSectors; ++sector) {
            const std::uint32_t topLeft = stack * (sunSectors + 1) + sector;
            const std::uint32_t topRight = topLeft + 1;
            const std::uint32_t bottomLeft = topLeft + sunSectors + 1;
            const std::uint32_t bottomRight = bottomLeft + 1;
            if (stack > 0) {
                sunIndices.insert(sunIndices.end(),
                    {topLeft, topRight, bottomLeft});
            }
            if (stack + 1 < sunStacks) {
                sunIndices.insert(sunIndices.end(),
                    {topRight, bottomRight, bottomLeft});
            }
        }
    }
    uploadMesh(gSun, sunVertices, sunIndices);

    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;
    // Skin regions. Arms and legs are 4x12x4 pixel limbs; each is split
    // between an upper and a lower box. Legacy 64x32 skins have no separate
    // left limbs, so they reuse the right ones.
    const bool legacySkin = gSkinSize.y < 64.0f;
    const glm::vec2 rightArm(40, 16);
    const glm::vec2 leftArm = legacySkin ? rightArm : glm::vec2(32, 48);
    const glm::vec2 rightLeg(0, 16);
    const glm::vec2 leftLeg = legacySkin ? rightLeg : glm::vec2(16, 48);
    const auto limb = [](const glm::vec2& at, float rowStart, float rowEnd) {
        return skinNet(at.x, at.y, 4, 12, 4, rowStart, rowEnd);
    };

    // Torso and head (joint 0).
    appendSkinnedBox(vertices, indices, {0.0f, 1.18f, 0.0f}, {0.78f, 0.82f, 0.38f}, 0,
        skinNet(16, 16, 8, 12, 4));
    appendSkinnedBox(vertices, indices, {0.0f, 1.86f, 0.0f}, {0.52f, 0.52f, 0.48f}, 0,
        skinNet(0, 0, 8, 8, 8));
    // Character's left arm (-X): upper arm, forearm.
    appendSkinnedBox(vertices, indices, {-0.39f, 1.22f, 0.0f}, {0.25f, 0.52f, 0.28f}, 1,
        limb(leftArm, 0, 6));
    appendSkinnedBox(vertices, indices, {-0.39f, 0.76f, 0.0f}, {0.22f, 0.42f, 0.24f}, 2,
        limb(leftArm, 6, 12));
    // Character's right arm (+X).
    appendSkinnedBox(vertices, indices, {0.39f, 1.22f, 0.0f}, {0.25f, 0.52f, 0.28f}, 3,
        limb(rightArm, 0, 6));
    appendSkinnedBox(vertices, indices, {0.39f, 0.76f, 0.0f}, {0.22f, 0.42f, 0.24f}, 4,
        limb(rightArm, 6, 12));
    // Character's left leg (-X): thigh, shin, foot.
    appendSkinnedBox(vertices, indices, {-0.21f, 0.56f, 0.0f}, {0.30f, 0.55f, 0.32f}, 5,
        limb(leftLeg, 0, 6));
    appendSkinnedBox(vertices, indices, {-0.21f, 0.20f, 0.02f}, {0.26f, 0.44f, 0.30f}, 6,
        limb(leftLeg, 6, 10));
    appendSkinnedBox(vertices, indices, {-0.21f, 0.035f, -0.09f}, {0.30f, 0.13f, 0.48f}, 6,
        limb(leftLeg, 10, 12));
    // Character's right leg (+X).
    appendSkinnedBox(vertices, indices, {0.21f, 0.56f, 0.0f}, {0.30f, 0.55f, 0.32f}, 7,
        limb(rightLeg, 0, 6));
    appendSkinnedBox(vertices, indices, {0.21f, 0.20f, 0.02f}, {0.26f, 0.44f, 0.30f}, 8,
        limb(rightLeg, 6, 10));
    appendSkinnedBox(vertices, indices, {0.21f, 0.035f, -0.09f}, {0.30f, 0.13f, 0.48f}, 8,
        limb(rightLeg, 10, 12));
    uploadMesh(gCharacter, vertices, indices);
    gCharacterBindVertices = vertices;
    gCharacterPosedVertices = vertices;
    createTrailMesh();

    // Puddle: a flat 1x1 square facing up; the water shader cuts it into an
    // irregular blob with soft edges.
    std::vector<Vertex> quad(4);
    const std::array<glm::vec2, 4> corners{
        glm::vec2(-0.5f, 0.5f), glm::vec2(0.5f, 0.5f),
        glm::vec2(0.5f, -0.5f), glm::vec2(-0.5f, -0.5f)};
    for (std::size_t i = 0; i < 4; ++i) {
        quad[i].position = {corners[i].x, 0.0f, corners[i].y};
        quad[i].normal = {0.0f, 1.0f, 0.0f};
        quad[i].uv = corners[i] + glm::vec2(0.5f);
    }
    uploadMesh(gPuddleQuad, quad, {0, 1, 2, 0, 2, 3});
}

GLuint createProceduralTexture(bool ground)
{
    constexpr int size = 128;
    std::vector<std::uint8_t> pixels(size * size * 3);
    std::mt19937 random(ground ? 719u : 486u);
    std::uniform_int_distribution<int> noise(-9, 9);

    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            int red = 0;
            int green = 0;
            int blue = 0;
            if (ground) {
                const bool tile = ((x / 16) + (y / 16)) % 2 == 0;
                const int variation = noise(random);
                red = (tile ? 91 : 72) + variation;
                green = (tile ? 112 : 91) + variation;
                blue = (tile ? 87 : 72) + variation;
                if (x % 16 == 0 || y % 16 == 0) {
                    red -= 18;
                    green -= 18;
                    blue -= 16;
                }
            } else {
                const bool mortar = y % 20 < 2
                    || (x + ((y / 20) % 2) * 16) % 32 < 2;
                const int row = y / 20;
                const int column = (x + (row % 2) * 16) % 32;
                const bool window = column >= 7 && column < 25
                    && y % 20 >= 4 && y % 20 < 17;
                const int variation = noise(random);
                if (window) {
                    red = 35 + variation;
                    green = 61 + variation;
                    blue = 77 + variation;
                } else if (mortar) {
                    red = 105 + variation;
                    green = 99 + variation;
                    blue = 85 + variation;
                } else {
                    red = 145 + variation;
                    green = 106 + variation;
                    blue = 75 + variation;
                }
            }
            const std::size_t offset =
                static_cast<std::size_t>((y * size + x) * 3);
            pixels[offset] = static_cast<std::uint8_t>(std::clamp(red, 0, 255));
            pixels[offset + 1] = static_cast<std::uint8_t>(std::clamp(green, 0, 255));
            pixels[offset + 2] = static_cast<std::uint8_t>(std::clamp(blue, 0, 255));
        }
    }

    GLuint texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, size, size, 0,
        GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    return texture;
}

GLuint createSunTexture()
{
    constexpr std::array<std::uint8_t, 3> pixel{255, 255, 255};
    GLuint texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 1, 1, 0,
        GL_RGB, GL_UNSIGNED_BYTE, pixel.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return texture;
}

void createShadowBuffer()
{
    glGenFramebuffers(1, &gShadowFramebuffer);
    glGenTextures(1, &gShadowTexture);
    glBindTexture(GL_TEXTURE_2D, gShadowTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24,
        kShadowSize, kShadowSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const GLfloat border[] = {1.0f, 1.0f, 1.0f, 1.0f};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    glBindFramebuffer(GL_FRAMEBUFFER, gShadowFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
        GL_TEXTURE_2D, gShadowTexture, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error("Could not create the shadow-map framebuffer.");
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// ---------------------------------------------------------------------------
// Minimal OBJ + MTL loader (positions, normals, UVs, polygon faces, materials
// with a diffuse colour). Enough for Kenney-style low-poly models.
// ---------------------------------------------------------------------------

bool fileExists(const std::string& path)
{
    return static_cast<bool>(std::ifstream(path));
}

std::string findAssetDirectory()
{
    std::vector<std::string> candidates;
    if (std::string(CG_ASSET_DIR).size() > 0) {
        candidates.push_back(CG_ASSET_DIR);
    }
    // Next to this source file (src/assets): __FILE__ is the path main.cpp
    // was compiled from, so this works wherever the program is run from.
    const std::string sourceFile = __FILE__;
    const std::size_t sourceSlash = sourceFile.find_last_of("/\\");
    if (sourceSlash != std::string::npos) {
        candidates.push_back(sourceFile.substr(0, sourceSlash + 1) + "assets");
    }
    const std::string shaderDir = CG_SHADER_DIR;
    const std::size_t slash = shaderDir.find_last_of("/\\");
    if (slash != std::string::npos) {
        candidates.push_back(shaderDir.substr(0, slash + 1) + "src/assets");
        candidates.push_back(shaderDir.substr(0, slash + 1) + "assets");
    }
    // Relative to the working directory: project root, build/, build/Release/.
    candidates.insert(candidates.end(),
        {"src/assets", "../src/assets", "../../src/assets",
         "assets", "../assets", "../../assets"});
    for (const std::string& candidate : candidates) {
        if (fileExists(candidate + "/trees/tree_default_dark.obj")) {
            return candidate;
        }
    }
    throw std::runtime_error(
        "Could not find src/assets/trees/tree_default_dark.obj. Run the program "
        "from the project folder or define CG_ASSET_DIR in CMakeLists.txt.");
}

std::unordered_map<std::string, glm::vec3> loadMtlColors(const std::string& path)
{
    std::unordered_map<std::string, glm::vec3> colors;
    std::ifstream file(path);
    std::string line;
    std::string current;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        std::string keyword;
        in >> keyword;
        if (keyword == "newmtl") {
            in >> current;
            colors[current] = glm::vec3(0.6f);
        } else if (keyword == "Kd" && !current.empty()) {
            glm::vec3 color;
            in >> color.r >> color.g >> color.b;
            colors[current] = color;
        }
    }
    return colors;
}

Model loadObjModel(const std::string& path)
{
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open model: " + path);
    }
    const std::string folder = path.substr(0, path.find_last_of("/\\") + 1);

    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> uvs;
    std::unordered_map<std::string, glm::vec3> materialColors;
    std::vector<std::string> materialOrder;
    std::unordered_map<std::string, std::vector<Vertex>> byMaterial;
    std::string material = "default";
    Model model;

    // "7", "7/3", "7//2", "7/3/2"; negative indices count from the end.
    const auto resolve = [](int index, std::size_t size) -> int {
        return index > 0 ? index - 1 : static_cast<int>(size) + index;
    };

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        std::string keyword;
        in >> keyword;
        if (keyword == "v") {
            glm::vec3 p;
            in >> p.x >> p.y >> p.z;
            positions.push_back(p);
        } else if (keyword == "vn") {
            glm::vec3 n;
            in >> n.x >> n.y >> n.z;
            normals.push_back(n);
        } else if (keyword == "vt") {
            glm::vec2 t;
            in >> t.x >> t.y;
            uvs.push_back(t);
        } else if (keyword == "mtllib") {
            std::string name;
            std::getline(in >> std::ws, name);
            while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) {
                name.pop_back();
            }
            const auto colors = loadMtlColors(folder + name);
            materialColors.insert(colors.begin(), colors.end());
        } else if (keyword == "usemtl") {
            in >> material;
        } else if (keyword == "f") {
            std::vector<Vertex> polygon;
            bool hasNormals = true;
            std::string token;
            while (in >> token) {
                int vi = 0;
                int ti = 0;
                int ni = 0;
                const std::size_t a = token.find('/');
                vi = std::stoi(token.substr(0, a));
                if (a != std::string::npos) {
                    const std::size_t b = token.find('/', a + 1);
                    const std::string t = token.substr(a + 1,
                        b == std::string::npos ? std::string::npos : b - a - 1);
                    if (!t.empty()) {
                        ti = std::stoi(t);
                    }
                    if (b != std::string::npos && b + 1 < token.size()) {
                        ni = std::stoi(token.substr(b + 1));
                    }
                }
                Vertex vertex;
                vertex.position = positions.at(
                    static_cast<std::size_t>(resolve(vi, positions.size())));
                if (ti != 0) {
                    vertex.uv = uvs.at(static_cast<std::size_t>(resolve(ti, uvs.size())));
                }
                if (ni != 0) {
                    vertex.normal = normals.at(
                        static_cast<std::size_t>(resolve(ni, normals.size())));
                } else {
                    hasNormals = false;
                }
                vertex.joints = {0, 0, 0, 0};
                vertex.weights = {1.0f, 0.0f, 0.0f, 0.0f};
                polygon.push_back(vertex);
                model.boundsMin = glm::min(model.boundsMin, vertex.position);
                model.boundsMax = glm::max(model.boundsMax, vertex.position);
            }
            if (polygon.size() < 3) {
                continue;
            }
            if (byMaterial.find(material) == byMaterial.end()) {
                materialOrder.push_back(material);
            }
            std::vector<Vertex>& target = byMaterial[material];
            // Fan-triangulate quads and larger polygons.
            for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
                std::array<Vertex, 3> triangle{polygon[0], polygon[i], polygon[i + 1]};
                if (!hasNormals) {
                    const glm::vec3 n = glm::cross(
                        triangle[1].position - triangle[0].position,
                        triangle[2].position - triangle[0].position);
                    const glm::vec3 flat = glm::length(n) > 1e-12f
                        ? glm::normalize(n) : glm::vec3(0.0f, 1.0f, 0.0f);
                    for (Vertex& v : triangle) {
                        v.normal = flat;
                    }
                }
                target.insert(target.end(), triangle.begin(), triangle.end());
            }
        }
    }

    for (const std::string& name : materialOrder) {
        const std::vector<Vertex>& vertices = byMaterial[name];
        std::vector<std::uint32_t> indices(vertices.size());
        for (std::size_t i = 0; i < indices.size(); ++i) {
            indices[i] = static_cast<std::uint32_t>(i);
        }
        ModelPart part;
        uploadMesh(part.mesh, vertices, indices);
        const auto color = materialColors.find(name);
        if (color != materialColors.end()) {
            part.color = color->second;
        }
        model.parts.push_back(part);
    }
    if (model.parts.empty()) {
        throw std::runtime_error("Model has no faces: " + path);
    }
    return model;
}

// Built-in skin used when src/assets/skin.png is missing: a face, dark hoodie,
// jeans and white trainers, painted straight into the standard 64x64 layout.
std::vector<std::uint8_t> createDefaultSkinPixels()
{
    constexpr int size = 64;
    std::vector<std::uint8_t> pixels(size * size * 4, 0);
    const auto set = [&](int x, int y, glm::ivec3 c) {
        const std::size_t o = static_cast<std::size_t>((y * size + x) * 4);
        pixels[o] = static_cast<std::uint8_t>(c.r);
        pixels[o + 1] = static_cast<std::uint8_t>(c.g);
        pixels[o + 2] = static_cast<std::uint8_t>(c.b);
        pixels[o + 3] = 255;
    };
    const auto fill = [&](const glm::vec4& r, glm::ivec3 c) {
        for (int y = static_cast<int>(r.y); y < static_cast<int>(r.w); ++y) {
            for (int x = static_cast<int>(r.x); x < static_cast<int>(r.z); ++x) {
                set(x, y, c);
            }
        }
    };
    const glm::ivec3 skin(224, 172, 140);
    const glm::ivec3 hair(70, 45, 30);
    const glm::ivec3 hoodie(52, 58, 78);
    const glm::ivec3 hoodieDark(40, 44, 60);
    const glm::ivec3 jeans(58, 90, 140);
    const glm::ivec3 shoe(235, 235, 235);
    const glm::ivec3 sole(90, 90, 90);

    // Head: skin all round, hair on top, back and upper sides, and a fringe.
    const SkinRects head = skinNet(0, 0, 8, 8, 8);
    for (const glm::vec4& r : head) fill(r, skin);
    fill(head[4], hair);
    fill(head[0], hair);
    fill({head[2].x, head[2].y, head[2].z, head[2].y + 3}, hair);
    fill({head[3].x, head[3].y, head[3].z, head[3].y + 3}, hair);
    const glm::vec4 face = head[1];   // front: x 8..16, y 8..16
    fill({face.x, face.y, face.z, face.y + 2}, hair);
    // Eyes (white + pupil), eyebrows, mouth.
    for (int side = 0; side < 2; ++side) {
        const int ex = static_cast<int>(face.x) + (side == 0 ? 1 : 5);
        const int ey = static_cast<int>(face.y) + 4;
        // White on the outside, pupil on the inside of each eye.
        set(side == 0 ? ex : ex + 1, ey, {255, 255, 255});
        set(side == 0 ? ex + 1 : ex, ey, {40, 70, 120});
        set(ex, ey - 1, hair);
        set(ex + 1, ey - 1, hair);
    }
    for (int x = 3; x < 5; ++x) set(static_cast<int>(face.x) + x, static_cast<int>(face.y) + 6, {150, 80, 70});

    // Torso: hoodie, darker back and sides, lighter zip down the front.
    const SkinRects body = skinNet(16, 16, 8, 12, 4);
    for (const glm::vec4& r : body) fill(r, hoodieDark);
    fill(body[1], hoodie);
    for (int y = static_cast<int>(body[1].y); y < static_cast<int>(body[1].w); ++y) {
        set(static_cast<int>(body[1].x) + 4, y, {150, 150, 160});
    }

    // Arms: hoodie sleeves, skin for the hands (bottom 2 rows).
    for (const glm::vec2 at : {glm::vec2(40, 16), glm::vec2(32, 48)}) {
        const SkinRects arm = skinNet(at.x, at.y, 4, 12, 4);
        for (const glm::vec4& r : arm) fill(r, hoodie);
        for (int f = 0; f < 4; ++f) fill({arm[f].x, arm[f].w - 2, arm[f].z, arm[f].w}, skin);
        fill(arm[5], skin);
    }

    // Legs: jeans, trainers on the bottom 2 rows, grey sole.
    for (const glm::vec2 at : {glm::vec2(0, 16), glm::vec2(16, 48)}) {
        const SkinRects leg = skinNet(at.x, at.y, 4, 12, 4);
        for (const glm::vec4& r : leg) fill(r, jeans);
        for (int f = 0; f < 4; ++f) fill({leg[f].x, leg[f].w - 2, leg[f].z, leg[f].w}, shoe);
        fill(leg[5], sole);
    }
    return pixels;
}

// Loads src/assets/skin.png if it exists (and stb_image.h is available);
// otherwise uses the built-in skin. Sets gSkinSize, which the character's
// UVs depend on, so call this before createMeshes().
void loadCharacterSkin()
{
    std::vector<std::uint8_t> pixels;
    int width = 64;
    int height = 64;
#if CG_HAS_STB_IMAGE
    std::string path;
    try {
        path = findAssetDirectory() + "/skin.png";
    } catch (const std::exception&) {
        path = "src/assets/skin.png";
    }
    int channels = 0;
    if (std::uint8_t* data = stbi_load(path.c_str(), &width, &height, &channels, 4)) {
        if (width == 64 && (height == 64 || height == 32)) {
            pixels.assign(data, data + width * height * 4);
            std::cout << "Loaded character skin " << path << '\n';
        } else {
            std::cerr << "Skin " << path << " is " << width << 'x' << height
                      << "; expected 64x64 or 64x32. Using the built-in skin.\n";
        }
        stbi_image_free(data);
    }
#endif
    if (pixels.empty()) {
        width = 64;
        height = 64;
        pixels = createDefaultSkinPixels();
    }
    gSkinSize = {static_cast<float>(width), static_cast<float>(height)};

    glGenTextures(1, &gSkinTexture);
    glBindTexture(GL_TEXTURE_2D, gSkinTexture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0,
        GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    // Nearest filtering keeps the pixel-art skin crisp.
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void loadTreeModels()
{
    const std::string folder = findAssetDirectory() + "/trees/";
    for (const char* name : {
             "tree_blocks_dark.obj", "tree_cone_dark.obj",
             "tree_default_dark.obj", "tree_detailed_dark.obj",
             "tree_fat_darkh.obj", "tree_oak_dark.obj"}) {
        gTreeModels.push_back(loadObjModel(folder + name));
    }
}

void loadForestPropModels()
{
    const std::string folder = findAssetDirectory() + "/trees/";
    for (const char* name : {
             "grass.obj", "grass_large.obj", "grass_leafs.obj",
             "grass_leafsLarge.obj", "stone_largeF.obj", "stone_smallH.obj"}) {
        gForestPropModels.push_back(loadObjModel(folder + name));
    }
}

// Places one tree: picks a model, scales it to a random height, rotates it,
// and stands it on the ground with its trunk centred on `ground`.
SceneObject makeTree(std::mt19937& random, const glm::vec2& ground)
{
    std::uniform_int_distribution<int> pick(
        0, static_cast<int>(gTreeModels.size()) - 1);
    std::uniform_real_distribution<float> heightRange(kTreeMinHeight, kTreeMaxHeight);
    std::uniform_real_distribution<float> spin(0.0f, 2.0f * kPi);
    std::uniform_real_distribution<float> shade(0.85f, 1.1f);

    SceneObject tree{};
    tree.model = pick(random);
    const Model& model = gTreeModels[static_cast<std::size_t>(tree.model)];
    const glm::vec3 size = model.boundsMax - model.boundsMin;
    const float scale = heightRange(random) / std::max(size.y, 1e-3f);
    const glm::vec3 pivot(
        (model.boundsMin.x + model.boundsMax.x) * 0.5f,
        model.boundsMin.y,
        (model.boundsMin.z + model.boundsMax.z) * 0.5f);

    glm::mat4 transform = glm::translate(glm::mat4(1.0f),
        glm::vec3(ground.x, 0.0f, ground.y));
    transform = glm::rotate(transform, spin(random), glm::vec3(0.0f, 1.0f, 0.0f));
    transform = glm::scale(transform, glm::vec3(scale));
    transform = glm::translate(transform, -pivot);
    tree.modelTransform = transform;

    // Collision box: the canopy footprint (any rotation), slightly shrunk so
    // the camera only pulls in when it would really be inside the leaves.
    const float footprint = std::max(size.x, size.z) * scale * 0.7f;
    tree.position = {ground.x, size.y * scale * 0.5f, ground.y};
    tree.scale = {footprint, size.y * scale, footprint};
    tree.collisionRadius = std::max(0.2f, footprint * 0.18f);
    const float tint = shade(random);
    tree.tint = glm::vec3(tint);
    return tree;
}

SceneObject makeForestProp(std::mt19937& random, const glm::vec2& ground,
    int modelIndex)
{
    const Model& model = gForestPropModels[static_cast<std::size_t>(modelIndex)];
    const glm::vec3 size = model.boundsMax - model.boundsMin;
    std::uniform_real_distribution<float> grassScale(2.5f, 3.5f);
    std::uniform_real_distribution<float> stoneScale(0.8f, 1.5f);
    std::uniform_real_distribution<float> spin(0.0f, 2.0f * kPi);
    std::uniform_real_distribution<float> shade(0.82f, 1.12f);

    const bool grass = modelIndex < kGrassModelCount;
    const float scale = grass ? grassScale(random) : stoneScale(random);
    const glm::vec3 pivot(
        (model.boundsMin.x + model.boundsMax.x) * 0.5f,
        model.boundsMin.y,
        (model.boundsMin.z + model.boundsMax.z) * 0.5f);
    glm::mat4 transform = glm::translate(glm::mat4(1.0f),
        glm::vec3(ground.x, 0.0f, ground.y));
    transform = glm::rotate(transform, spin(random), glm::vec3(0.0f, 1.0f, 0.0f));
    transform = glm::scale(transform, glm::vec3(scale));
    transform = glm::translate(transform, -pivot);

    SceneObject prop{};
    prop.model = modelIndex;
    prop.modelTransform = transform;
    prop.position = {ground.x, size.y * scale * 0.5f, ground.y};
    prop.scale = size * scale;
    prop.collisionRadius = std::max(size.x, size.z) * scale * 0.5f;
    const float tint = shade(random);
    prop.tint = grass
        ? glm::vec3(0.55f, 0.82f, 0.48f) * tint
        : glm::vec3(0.76f, 0.78f, 0.82f) * tint;
    return prop;
}

void drawModel(const Program& program, const Model& model,
    const glm::mat4& transform, const glm::vec3& tint, bool shadowPass)
{
    glUniformMatrix4fv(program.model, 1, GL_FALSE, glm::value_ptr(transform));
    glUniform1i(program.skinned, GL_FALSE);
    if (!shadowPass) {
        const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(transform));
        glUniformMatrix3fv(program.normalMatrix, 1, GL_FALSE,
            glm::value_ptr(normalMatrix));
        glUniform1f(program.tiling, 1.0f);
        glUniform2f(program.textureOffset, 0.0f, 0.0f);
        glUniform1f(program.emissive, 0.0f);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, gSunTexture);   // plain white texture
    }
    for (const ModelPart& part : model.parts) {
        if (!shadowPass) {
            const glm::vec3 color = part.color * tint;
            glUniform3fv(program.tint, 1, glm::value_ptr(color));
        }
        glBindVertexArray(part.mesh.vao);
        glDrawElements(GL_TRIANGLES, part.mesh.indexCount, GL_UNSIGNED_INT, nullptr);
    }
}

void updateForestChunks()
{
    const std::int64_t centerX = static_cast<std::int64_t>(std::floor(
        static_cast<double>(gCharacterPosition.x) / kForestChunkSize));
    const std::int64_t centerZ = static_cast<std::int64_t>(std::floor(
        static_cast<double>(gCharacterPosition.y) / kForestChunkSize));
    if (gForestChunksInitialized
        && centerX == gLoadedChunkX && centerZ == gLoadedChunkZ) {
        return;
    }

    gTrees.clear();
    gForestProps.clear();
    gPuddles.clear();
    for (int chunkXOffset = -kForestChunkRadius;
         chunkXOffset <= kForestChunkRadius; ++chunkXOffset) {
        for (int chunkZOffset = -kForestChunkRadius;
             chunkZOffset <= kForestChunkRadius; ++chunkZOffset) {
            const std::int64_t chunkX = centerX + chunkXOffset;
            const std::int64_t chunkZ = centerZ + chunkZOffset;
            const std::uint32_t seed =
                static_cast<std::uint32_t>(chunkX) * 0x9E3779B9u
                ^ static_cast<std::uint32_t>(chunkZ) * 0x85EBCA6Bu;
            std::mt19937 random(seed);
            std::uniform_real_distribution<float> chance(0.0f, 1.0f);
            const float cell = static_cast<float>(kForestChunkSize) / kTreeCellsPerChunk;
            std::uniform_real_distribution<float> jitter(cell * 0.2f, cell * 0.8f);
            const float chunkOriginX =
                static_cast<float>(chunkX) * static_cast<float>(kForestChunkSize);
            const float chunkOriginZ =
                static_cast<float>(chunkZ) * static_cast<float>(kForestChunkSize);

            for (int xCell = 0; xCell < kTreeCellsPerChunk; ++xCell) {
                for (int zCell = 0; zCell < kTreeCellsPerChunk; ++zCell) {
                    // Draw every random number even when skipping, so a
                    // chunk always generates the same forest.
                    const bool place = chance(random) < kTreeDensity;
                    const glm::vec2 ground(
                        chunkOriginX + xCell * cell + jitter(random),
                        chunkOriginZ + zCell * cell + jitter(random));
                    std::mt19937 treeRandom(static_cast<std::uint32_t>(random()));
                    if (!place || glm::length(ground) < kTreeClearRadius) {
                        continue;
                    }
                    gTrees.push_back(makeTree(treeRandom, ground));
                }
            }

            // Low ground props use a separate random stream so adding assets
            // does not change the established tree layout.
            std::mt19937 propRandom(seed ^ 0xA511E9B3u);
            std::uniform_int_distribution<int> grassCount(20, 25);
            std::uniform_int_distribution<int> stoneCount(1, 3);
            std::uniform_real_distribution<float> propOffset(
                1.5f, static_cast<float>(kForestChunkSize) - 1.5f);
            const auto scatterProps = [&](int count, int firstModel, int lastModel) {
                std::uniform_int_distribution<int> propModel(firstModel, lastModel);
                for (int i = 0; i < count; ++i) {
                    const glm::vec2 ground(
                        chunkOriginX + propOffset(propRandom),
                        chunkOriginZ + propOffset(propRandom));
                    const int modelIndex = propModel(propRandom);
                    SceneObject prop = makeForestProp(propRandom, ground, modelIndex);
                    bool clear = glm::length(ground) > kTreeClearRadius + 1.0f;
                    for (const SceneObject& tree : gTrees) {
                        if (glm::distance(ground,
                                glm::vec2(tree.position.x, tree.position.z))
                            < prop.collisionRadius + tree.collisionRadius + 0.3f) {
                            clear = false;
                            break;
                        }
                    }
                    if (clear) {
                        for (const SceneObject& existing : gForestProps) {
                            if (glm::distance(ground,
                                    glm::vec2(existing.position.x, existing.position.z))
                                < prop.collisionRadius + existing.collisionRadius + 0.3f) {
                                clear = false;
                                break;
                            }
                        }
                    }
                    if (clear) {
                        gForestProps.push_back(prop);
                    }
                }
            };
            scatterProps(grassCount(propRandom), 0, kGrassModelCount - 1);
            scatterProps(stoneCount(propRandom), kLargeStoneModelIndex,
                static_cast<int>(gForestPropModels.size()) - 1);

            // Puddles, from their own random stream so the trees stay exactly
            // as before. Kept away from the chunk edge, the spawn point and
            // tree trunks.
            std::mt19937 puddleRandom(seed ^ 0x5BD1E995u);
            std::uniform_int_distribution<int> puddleCount(0, kMaxPuddlesPerChunk);
            std::uniform_real_distribution<float> puddleSize(kPuddleMinRadius, kPuddleMaxRadius);
            std::uniform_real_distribution<float> unit(0.0f, 1.0f);
            const int puddles = puddleCount(puddleRandom);
            for (int i = 0; i < puddles; ++i) {
                Puddle puddle;
                puddle.radius = puddleSize(puddleRandom);
                const float margin = puddle.radius + 0.5f;
                const float span = static_cast<float>(kForestChunkSize) - 2.0f * margin;
                puddle.center = {chunkOriginX + margin + unit(puddleRandom) * span,
                                 chunkOriginZ + margin + unit(puddleRandom) * span};
                puddle.seed = unit(puddleRandom) * 100.0f;
                bool clear = glm::length(puddle.center) > puddle.radius + 1.5f;
                for (const SceneObject& tree : gTrees) {
                    if (glm::distance(puddle.center, glm::vec2(tree.position.x, tree.position.z))
                        < puddle.radius + tree.collisionRadius + 0.4f) {
                        clear = false;
                        break;
                    }
                }
                if (clear) {
                    for (const SceneObject& prop : gForestProps) {
                        if (prop.model < kGrassModelCount) {
                            continue;
                        }
                        if (glm::distance(puddle.center,
                                glm::vec2(prop.position.x, prop.position.z))
                            < puddle.radius + prop.collisionRadius + 0.3f) {
                            clear = false;
                            break;
                        }
                    }
                }
                if (clear) {
                    gPuddles.push_back(puddle);
                }
            }
        }
    }
    gLoadedChunkX = centerX;
    gLoadedChunkZ = centerZ;
    gForestChunksInitialized = true;
}

glm::mat4 boxModel(const SceneObject& object)
{
    glm::mat4 model(1.0f);
    model = glm::translate(model, object.position);
    return glm::scale(model, object.scale);
}

std::array<glm::mat4, kBoneCount> createBonePalette(float phase, float walkAmount)
{
    const glm::mat4 identity(1.0f);
    const auto translate = [](float x, float y, float z) {
        return glm::translate(glm::mat4(1.0f), glm::vec3(x, y, z));
    };
    const auto rotateX = [](float angle) {
        return glm::rotate(glm::mat4(1.0f), angle, glm::vec3(1, 0, 0));
    };

    std::array<glm::mat4, kBoneCount> rest{};
    std::array<glm::mat4, kBoneCount> pose{};
    rest[0] = identity;
    rest[1] = translate(-0.39f, 1.48f, 0.0f);
    rest[2] = translate(-0.39f, 1.00f, 0.0f);
    rest[3] = translate(0.39f, 1.48f, 0.0f);
    rest[4] = translate(0.39f, 1.00f, 0.0f);
    rest[5] = translate(-0.21f, 0.78f, 0.0f);
    rest[6] = translate(-0.21f, 0.36f, 0.0f);
    rest[7] = translate(0.21f, 0.78f, 0.0f);
    rest[8] = translate(0.21f, 0.36f, 0.0f);

    const float stride = std::sin(phase) * 0.55f * walkAmount;
    const float kneeLeft = std::max(0.0f, std::sin(phase + kPi))
        * 0.50f * walkAmount;
    const float kneeRight = std::max(0.0f, std::sin(phase))
        * 0.50f * walkAmount;
    pose[0] = identity;
    pose[1] = translate(-0.39f, 1.48f, 0.0f) * rotateX(-stride * 0.8f);
    pose[2] = pose[1] * translate(0.0f, -0.48f, 0.0f) * rotateX(-0.12f);
    pose[3] = translate(0.39f, 1.48f, 0.0f) * rotateX(stride * 0.8f);
    pose[4] = pose[3] * translate(0.0f, -0.48f, 0.0f) * rotateX(-0.12f);
    pose[5] = translate(-0.21f, 0.78f, 0.0f) * rotateX(stride);
    pose[6] = pose[5] * translate(0.0f, -0.42f, 0.0f) * rotateX(kneeLeft);
    pose[7] = translate(0.21f, 0.78f, 0.0f) * rotateX(-stride);
    pose[8] = pose[7] * translate(0.0f, -0.42f, 0.0f) * rotateX(kneeRight);

    std::array<glm::mat4, kBoneCount> palette{};
    for (int i = 0; i < kBoneCount; ++i) {
        palette[static_cast<std::size_t>(i)] =
            pose[static_cast<std::size_t>(i)]
            * glm::inverse(rest[static_cast<std::size_t>(i)]);
    }
    return palette;
}

void drawCube(const Program& program, const glm::mat4& model,
    bool shadowPass, int texture, const glm::vec3& tint,
    float tiling = 1.0f, float emissive = 0.0f,
    const glm::vec2& textureOffset = glm::vec2(0.0f))
{
    glUniformMatrix4fv(program.model, 1, GL_FALSE, glm::value_ptr(model));
    glUniform1i(program.skinned, GL_FALSE);
    if (!shadowPass) {
        const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(model));
        glUniformMatrix3fv(program.normalMatrix, 1, GL_FALSE,
            glm::value_ptr(normalMatrix));
        glUniform3fv(program.tint, 1, glm::value_ptr(tint));
        glUniform1f(program.tiling, tiling);
        glUniform2fv(program.textureOffset, 1, glm::value_ptr(textureOffset));
        glUniform1f(program.emissive, emissive);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture == 0 ? gGroundTexture : gWallTexture);
    }
    glBindVertexArray(gCube.vao);
    glDrawElements(GL_TRIANGLES, gCube.indexCount, GL_UNSIGNED_INT, nullptr);
}

// Applies the bone palette to the bind-pose vertices on the CPU and uploads
// the result. Each vertex follows exactly one bone (weight 1 on joints[0]).
void updateCharacterMesh(const std::array<glm::mat4, kBoneCount>& bones)
{
    for (std::size_t i = 0; i < gCharacterBindVertices.size(); ++i) {
        const Vertex& source = gCharacterBindVertices[i];
        Vertex& posed = gCharacterPosedVertices[i];
        const std::uint32_t joint = std::min<std::uint32_t>(
            source.joints[0], kBoneCount - 1);
        const glm::mat4& bone = bones[joint];
        posed.position = glm::vec3(bone * glm::vec4(source.position, 1.0f));
        posed.normal = glm::normalize(glm::mat3(bone) * source.normal);
    }
    glBindBuffer(GL_ARRAY_BUFFER, gCharacter.vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0,
        static_cast<GLsizeiptr>(gCharacterPosedVertices.size() * sizeof(Vertex)),
        gCharacterPosedVertices.data());
}

void drawCharacter(const Program& program, const glm::mat4& model,
    const std::array<glm::mat4, kBoneCount>& bones, bool shadowPass)
{
    updateCharacterMesh(bones);
    glUniformMatrix4fv(program.model, 1, GL_FALSE, glm::value_ptr(model));
    // Already posed on the CPU, so the shader must not skin it again.
    glUniform1i(program.skinned, GL_FALSE);
    if (!shadowPass) {
        const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(model));
        glUniformMatrix3fv(program.normalMatrix, 1, GL_FALSE,
            glm::value_ptr(normalMatrix));
        glUniform3f(program.tint, 1.0f, 1.0f, 1.0f);   // show the skin's own colours
        glUniform1f(program.tiling, 1.0f);
        glUniform2f(program.textureOffset, 0.0f, 0.0f);
        glUniform1f(program.emissive, 0.0f);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, gSkinTexture);
    }
    glBindVertexArray(gCharacter.vao);
    glDrawElements(GL_TRIANGLES, gCharacter.indexCount, GL_UNSIGNED_INT, nullptr);
}

void appendTrailPoint(const glm::vec2& position)
{
    std::vector<glm::vec2>& points = gTrail.points;
    const std::size_t n = points.size();
    if (n >= 2) {
        const glm::vec2 previous = glm::normalize(points[n - 1] - points[n - 2]);
        const glm::vec2 next = position - points[n - 1];
        if (glm::dot(next, next) > 1e-10f
            && glm::dot(previous, glm::normalize(next)) > kTrailStraightness) {
            // Still going straight: slide the last point forward instead of
            // adding a new one.
            points[n - 1] = position;
            gTrail.dirtyFrom = std::min(gTrail.dirtyFrom, n >= 2 ? n - 2 : 0);
            return;
        }
    }
    points.push_back(position);
    gTrail.dirtyFrom = std::min(gTrail.dirtyFrom, n >= 1 ? n - 1 : 0);
}

void recordTrailPosition()
{
    const glm::vec2 current = gCharacterPosition;
    if (!gTrail.initialized) {
        gTrail.lastCharacterPosition = current;
        gTrail.initialized = true;
        appendTrailPoint(current);   // the starting point
        return;
    }

    const glm::vec2 segment = current - gTrail.lastCharacterPosition;
    const float segmentLength = glm::length(segment);
    if (segmentLength <= 1e-6f) {
        return;
    }

    const glm::vec2 direction = segment / segmentLength;
    float traveled = 0.0f;
    bool sampled = false;
    float distanceToNextSample = kTrailSpacing - gTrail.distanceSinceSample;
    while (segmentLength - traveled >= distanceToNextSample - 1e-6f) {
        traveled += distanceToNextSample;
        appendTrailPoint(gTrail.lastCharacterPosition + direction * traveled);
        distanceToNextSample = kTrailSpacing;
        sampled = true;
    }
    // Carry leftover distance into the next frame (walking moves ~0.06 m per
    // frame, less than the spacing, so it has to add up across frames).
    gTrail.distanceSinceSample = sampled
        ? segmentLength - traveled
        : gTrail.distanceSinceSample + segmentLength;
    gTrail.lastCharacterPosition = current;
}

// Grows the trail's GPU buffers (doubling) when the path outgrows them.
void ensureTrailCapacity(std::size_t pointCount)
{
    if (pointCount <= gTrail.gpuCapacity) {
        return;
    }
    gTrail.gpuCapacity = std::max<std::size_t>(1024, pointCount * 2);
    std::vector<std::uint32_t> indices;
    indices.reserve((gTrail.gpuCapacity - 1) * 6);
    for (std::size_t i = 0; i + 1 < gTrail.gpuCapacity; ++i) {
        const std::uint32_t base = static_cast<std::uint32_t>(i * 2);
        indices.insert(indices.end(), {
            base, base + 1, base + 3, base, base + 3, base + 2});
    }
    glBindVertexArray(gTrailMesh.vao);
    glBindBuffer(GL_ARRAY_BUFFER, gTrailMesh.vbo);
    glBufferData(GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(gTrail.gpuCapacity * 2 * sizeof(Vertex)),
        nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gTrailMesh.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(indices.size() * sizeof(std::uint32_t)),
        indices.data(), GL_DYNAMIC_DRAW);
    glBindVertexArray(0);
    gTrail.dirtyFrom = 0;   // the new buffer is empty: upload everything
}

// Builds the ribbon from the starting point, through every recorded point, to
// the character's current position. Only vertices that changed since the last
// frame (normally just the last few) are rebuilt and uploaded.
void updateTrailMesh()
{
    const std::vector<glm::vec2>& recorded = gTrail.points;
    if (recorded.empty()) {
        gTrailIndexCount = 0;
        return;
    }
    const std::size_t count = recorded.size() + 1;   // + head at the character
    const auto pointAt = [&](std::size_t i) {
        return i < recorded.size() ? recorded[i] : gCharacterPosition;
    };

    ensureTrailCapacity(count);
    gTrailVertices.resize(count * 2);

    // The head moves every frame, which also bends the last recorded point.
    const std::size_t first = std::min(gTrail.dirtyFrom, recorded.size() - 1);
    for (std::size_t i = first; i < count; ++i) {
        const glm::vec2 current = pointAt(i);
        const glm::vec2 previous = pointAt(i == 0 ? 0 : i - 1);
        const glm::vec2 next = pointAt(i + 1 < count ? i + 1 : i);
        glm::vec2 tangent = next - previous;
        if (glm::dot(tangent, tangent) <= 1e-8f) {
            tangent = glm::vec2(
                -std::sin(gCharacterYaw), -std::cos(gCharacterYaw));
        }
        tangent = glm::normalize(tangent);
        const glm::vec2 side(tangent.y, -tangent.x);
        const std::array<glm::vec2, 2> edges{
            current - side * kTrailHalfWidth, current + side * kTrailHalfWidth};
        for (std::size_t edge = 0; edge < 2; ++edge) {
            Vertex& vertex = gTrailVertices[i * 2 + edge];
            vertex.position = {edges[edge].x, 0.045f, edges[edge].y};
            vertex.normal = {0.0f, 1.0f, 0.0f};
            vertex.uv = {static_cast<float>(edge), 0.5f};
            vertex.joints = {0, 0, 0, 0};
            vertex.weights = {1.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    glBindBuffer(GL_ARRAY_BUFFER, gTrailMesh.vbo);
    glBufferSubData(GL_ARRAY_BUFFER,
        static_cast<GLintptr>(first * 2 * sizeof(Vertex)),
        static_cast<GLsizeiptr>((count - first) * 2 * sizeof(Vertex)),
        gTrailVertices.data() + first * 2);
    gTrailIndexCount = static_cast<GLsizei>((count - 1) * 6);
    gTrail.dirtyFrom = recorded.size() - 1;
}

void drawTrail(const Program& program)
{
    if (gTrailIndexCount == 0) {
        return;
    }

    const glm::mat4 model(1.0f);
    const glm::mat3 normalMatrix(1.0f);
    glUniformMatrix4fv(program.model, 1, GL_FALSE, glm::value_ptr(model));
    glUniform1i(program.skinned, GL_FALSE);
    glUniformMatrix3fv(program.normalMatrix, 1, GL_FALSE,
        glm::value_ptr(normalMatrix));
    glUniform3f(program.tint, 0.10f, 0.62f, 1.0f);
    glUniform1f(program.tiling, 1.0f);
    glUniform2f(program.textureOffset, 0.0f, 0.0f);
    glUniform1f(program.emissive, 2.8f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, gSunTexture);
    glBindVertexArray(gTrailMesh.vao);
    // The ribbon is flat on the ground; draw both sides so its winding
    // doesn't matter.
    glDisable(GL_CULL_FACE);
    glDrawElements(GL_TRIANGLES, gTrailIndexCount, GL_UNSIGNED_INT, nullptr);
    glEnable(GL_CULL_FACE);
}

void drawSun(const Program& program)
{
    const glm::vec3 position = glm::vec3(
        gCharacterPosition.x, 0.95f, gCharacterPosition.y)
        + sunDirection() * 36.0f;
    glm::mat4 model(1.0f);
    model = glm::translate(model, position);
    model = glm::scale(model, glm::vec3(1.35f));

    glUniformMatrix4fv(program.model, 1, GL_FALSE, glm::value_ptr(model));
    glUniform1i(program.skinned, GL_FALSE);
    const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(model));
    glUniformMatrix3fv(program.normalMatrix, 1, GL_FALSE,
        glm::value_ptr(normalMatrix));
    glUniform3f(program.tint, 1.0f, 0.60f, 0.20f);
    glUniform1f(program.tiling, 1.0f);
    glUniform2f(program.textureOffset, 0.0f, 0.0f);
    glUniform1f(program.emissive, 3.0f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, gSunTexture);
    glBindVertexArray(gSun.vao);
    glDrawElements(GL_TRIANGLES, gSun.indexCount, GL_UNSIGNED_INT, nullptr);
}

void renderSceneObjects(const Program& program, bool shadowPass,
    const glm::mat4& lightViewProjection, bool skipGround = false)
{
    glUniformMatrix4fv(program.lightViewProjection, 1, GL_FALSE,
        glm::value_ptr(lightViewProjection));
    const SceneObject ground{
        {gCharacterPosition.x, -0.14f, gCharacterPosition.y},
        {kGroundSize, 0.25f, kGroundSize},
        {1.0f, 1.0f, 1.0f}, kGroundTextureTiling, 0};
    const glm::vec2 groundTextureOffset(
        static_cast<float>(std::fmod(
            -static_cast<double>(gCharacterPosition.x) * kGroundTextureTiling
                / kGroundSize, 1.0)),
        static_cast<float>(std::fmod(
            static_cast<double>(gCharacterPosition.y) * kGroundTextureTiling
                / kGroundSize, 1.0)));
    // The reflection pass skips the ground: mirrored, it would sit just
    // above the water and hide the whole reflection.
    if (!skipGround) {
        drawCube(program, boxModel(ground), shadowPass, ground.texture,
            ground.tint, ground.textureTiling, 0.0f, groundTextureOffset);
    }

    // Trees: skip ones hidden by fog (and, for the shadow map, ones outside
    // the area it covers). Culling is off because leaves can be single-sided.
    glDisable(GL_CULL_FACE);
    const float drawDistance = shadowPass ? kTreeShadowDistance : kTreeDrawDistance;
    for (const SceneObject& object : gTrees) {
        if (glm::length(glm::vec2(object.position.x, object.position.z)
                - gCharacterPosition) > drawDistance) {
            continue;
        }
        if (object.model >= 0) {
            drawModel(program, gTreeModels[static_cast<std::size_t>(object.model)],
                object.modelTransform, object.tint, shadowPass);
        } else {
            drawCube(program, boxModel(object), shadowPass, object.texture,
                object.tint, object.textureTiling);
        }
    }
    for (const SceneObject& prop : gForestProps) {
        if (glm::length(glm::vec2(prop.position.x, prop.position.z)
                - gCharacterPosition) > drawDistance) {
            continue;
        }
        drawModel(program,
            gForestPropModels[static_cast<std::size_t>(prop.model)],
            prop.modelTransform, prop.tint, shadowPass);
    }
    glEnable(GL_CULL_FACE);

    if (!shadowPass) {
        drawTrail(program);
    }

    if (!shadowPass) {
        drawSun(program);
    }

    const glm::vec3 characterPosition(
        gCharacterPosition.x,
        std::abs(std::sin(gCharacterPhase)) * 0.035f * gCharacterWalkAmount,
        gCharacterPosition.y);
    glm::mat4 characterModel(1.0f);
    characterModel = glm::translate(characterModel, characterPosition);
    characterModel = glm::rotate(characterModel, gCharacterYaw,
        glm::vec3(0.0f, 1.0f, 0.0f));
    const auto bones = createBonePalette(gCharacterPhase, gCharacterWalkAmount);
    drawCharacter(program, characterModel, bones, shadowPass);
}

void framebufferSizeCallback(GLFWwindow*, int width, int height)
{
    gFramebufferWidth = std::max(width, 1);
    gFramebufferHeight = std::max(height, 1);
    glViewport(0, 0, gFramebufferWidth, gFramebufferHeight);
    if (gPost.sceneFramebuffer != 0) {
        resizePostProcessingTargets(gFramebufferWidth, gFramebufferHeight);
    }
}

void mouseCallback(GLFWwindow*, double x, double y)
{
    if (gFirstMouse) {
        gLastMouseX = x;
        gLastMouseY = y;
        gFirstMouse = false;
        return;
    }

    const float xOffset = static_cast<float>(x - gLastMouseX);
    const float yOffset = static_cast<float>(gLastMouseY - y);
    gLastMouseX = x;
    gLastMouseY = y;
    constexpr float sensitivity = 0.10f;
    gCharacterYaw -= glm::radians(xOffset * sensitivity);
    gCamera.pitch = std::clamp(gCamera.pitch - yOffset * sensitivity,
        -80.0f, -3.0f);
}

void scrollCallback(GLFWwindow*, double, double yOffset)
{
    gCamera.fov = std::clamp(
        gCamera.fov - static_cast<float>(yOffset), 30.0f, 80.0f);
}

void keyCallback(GLFWwindow* window, int key, int, int action, int)
{
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
    if (action == GLFW_PRESS && key == GLFW_KEY_SPACE) {
        gAnimating = !gAnimating;
    }
    if (action == GLFW_PRESS && key == GLFW_KEY_R) {
        gCamera = Camera{};
        gFirstMouse = true;
    }
}

void updateCamera(float deltaTime)
{
    const float speed = (glfwGetKey(gWindow, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS)
        ? 100.0f : 65.0f;
    const float adjustment = speed * deltaTime;

    if (glfwGetKey(gWindow, GLFW_KEY_W) == GLFW_PRESS) {
        gCamera.distance = std::max(3.5f, gCamera.distance - adjustment * 0.12f);
    }
    if (glfwGetKey(gWindow, GLFW_KEY_S) == GLFW_PRESS) {
        gCamera.distance = std::min(22.0f, gCamera.distance + adjustment * 0.12f);
    }
    if (glfwGetKey(gWindow, GLFW_KEY_Q) == GLFW_PRESS) {
        gCamera.pitch = std::min(-3.0f, gCamera.pitch + adjustment * 0.5f);
    }
    if (glfwGetKey(gWindow, GLFW_KEY_E) == GLFW_PRESS) {
        gCamera.pitch = std::max(-80.0f, gCamera.pitch - adjustment * 0.5f);
    }
}

void updateCharacter(float deltaTime)
{
    const bool turnLeft = glfwGetKey(gWindow, GLFW_KEY_LEFT) == GLFW_PRESS
        || glfwGetKey(gWindow, GLFW_KEY_A) == GLFW_PRESS;
    const bool turnRight = glfwGetKey(gWindow, GLFW_KEY_RIGHT) == GLFW_PRESS
        || glfwGetKey(gWindow, GLFW_KEY_D) == GLFW_PRESS;
    const bool moveForward = glfwGetKey(gWindow, GLFW_KEY_UP) == GLFW_PRESS;
    const bool moveBackward = glfwGetKey(gWindow, GLFW_KEY_DOWN) == GLFW_PRESS;
    constexpr float turnSpeed = glm::radians(120.0f);

    if (turnLeft != turnRight) {
        gCharacterYaw += (turnLeft ? 1.0f : -1.0f) * turnSpeed * deltaTime;
    }

    const float movement = static_cast<float>(moveForward)
        - static_cast<float>(moveBackward);
    const bool moving = movement != 0.0f;
    if (moving) {
        const glm::vec2 forward(
            -std::sin(gCharacterYaw), -std::cos(gCharacterYaw));
        const glm::vec2 displacement = forward * (movement * 3.5f * deltaTime);
        const int stepCount = std::max(1, static_cast<int>(
            std::ceil(glm::length(displacement) / 0.08f)));
        const glm::vec2 step = displacement / static_cast<float>(stepCount);
        const auto moveTo = [&](const glm::vec2& position) {
            gDistanceTravelled += static_cast<double>(
                glm::distance(gCharacterPosition, position));
            gCharacterPosition = position;
        };

        const auto collidesWithObstacle = [](const glm::vec2& position) {
            for (const SceneObject& tree : gTrees) {
                const glm::vec2 treePosition(tree.position.x, tree.position.z);
                const float minimumDistance =
                    kCharacterCollisionRadius + tree.collisionRadius;
                const glm::vec2 offset = position - treePosition;
                if (glm::dot(offset, offset)
                    < minimumDistance * minimumDistance) {
                    return true;
                }
            }
            for (const SceneObject& prop : gForestProps) {
                if (prop.model != kLargeStoneModelIndex) {
                    continue;
                }
                const glm::vec2 stonePosition(prop.position.x, prop.position.z);
                const float minimumDistance =
                    kCharacterCollisionRadius + prop.collisionRadius;
                const glm::vec2 offset = position - stonePosition;
                if (glm::dot(offset, offset)
                    < minimumDistance * minimumDistance) {
                    return true;
                }
            }
            return false;
        };

        for (int i = 0; i < stepCount; ++i) {
            const glm::vec2 candidate = gCharacterPosition + step;
            if (!collidesWithObstacle(candidate)) {
                moveTo(candidate);
                continue;
            }

            // Resolve axes separately so the character can slide along an
            // obstacle instead of getting stuck against its collision circle.
            const glm::vec2 alongX =
                gCharacterPosition + glm::vec2(step.x, 0.0f);
            if (!collidesWithObstacle(alongX)) {
                moveTo(alongX);
            }
            const glm::vec2 alongZ =
                gCharacterPosition + glm::vec2(0.0f, step.y);
            if (!collidesWithObstacle(alongZ)) {
                moveTo(alongZ);
            }
        }
    }

    const float targetWalkAmount = gAnimating && moving ? 1.0f : 0.0f;
    gCharacterWalkAmount += std::clamp(
        targetWalkAmount - gCharacterWalkAmount,
        -6.0f * deltaTime, 6.0f * deltaTime);
    if (gAnimating) {
        gCharacterPhase += deltaTime * (moving ? 5.0f : 1.0f);
    }
}

// Aim at the center of the animated character bounds, rather than a fixed
// point that can drift as the pose and facing direction change.
glm::vec3 followCameraTarget()
{
    const glm::vec3 characterPosition(
        gCharacterPosition.x,
        std::abs(std::sin(gCharacterPhase)) * 0.035f * gCharacterWalkAmount,
        gCharacterPosition.y);
    glm::mat4 characterModel(1.0f);
    characterModel = glm::translate(characterModel, characterPosition);
    characterModel = glm::rotate(characterModel, gCharacterYaw,
        glm::vec3(0.0f, 1.0f, 0.0f));
    const auto bones = createBonePalette(gCharacterPhase, gCharacterWalkAmount);

    glm::vec3 boundsMin(std::numeric_limits<float>::max());
    glm::vec3 boundsMax(std::numeric_limits<float>::lowest());
    for (const Vertex& vertex : gCharacterBindVertices) {
        const std::uint32_t joint = std::min<std::uint32_t>(
            vertex.joints[0], kBoneCount - 1);
        const glm::vec3 worldPosition = glm::vec3(
            characterModel * bones[joint] * glm::vec4(vertex.position, 1.0f));
        boundsMin = glm::min(boundsMin, worldPosition);
        boundsMax = glm::max(boundsMax, worldPosition);
    }
    return (boundsMin + boundsMax) * 0.5f;
}

// Direction from the camera towards the character: always the character's
// own forward direction (tilted by the pitch), so the camera sits directly
// behind it.
glm::vec3 followCameraForward()
{
    return gCamera.front(-90.0f - glm::degrees(gCharacterYaw));
}

// Distance along a ray to an axis-aligned box, or -1 if it misses or the
// ray starts inside the box.
float rayBoxDistance(const glm::vec3& origin, const glm::vec3& direction,
    const glm::vec3& boxMin, const glm::vec3& boxMax)
{
    if (glm::all(glm::greaterThanEqual(origin, boxMin))
        && glm::all(glm::lessThanEqual(origin, boxMax))) {
        return -1.0f;
    }
    float tNear = 0.0f;
    float tFar = std::numeric_limits<float>::max();
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(direction[axis]) < 1e-6f) {
            if (origin[axis] < boxMin[axis] || origin[axis] > boxMax[axis]) {
                return -1.0f;
            }
            continue;
        }
        float t1 = (boxMin[axis] - origin[axis]) / direction[axis];
        float t2 = (boxMax[axis] - origin[axis]) / direction[axis];
        if (t1 > t2) {
            std::swap(t1, t2);
        }
        tNear = std::max(tNear, t1);
        tFar = std::min(tFar, t2);
        if (tNear > tFar) {
            return -1.0f;
        }
    }
    return tNear;
}

// Keeps the chase camera from ending up inside or behind a tree, which
// is what hid the character. The camera snaps in when something is in the
// way and eases back out when the view clears.
void updateFollowCamera(float deltaTime)
{
    const glm::vec3 target = followCameraTarget();
    const glm::vec3 backwards = -followCameraForward();
    constexpr float treePadding = 0.35f;

    // Closest the camera may get while still fitting the whole character
    // (about 1.15 units above and below the target) in the vertical FOV.
    const float minimumDistance =
        1.25f / std::tan(glm::radians(gCamera.fov) * 0.5f);

    float wanted = gCamera.distance;
    for (const SceneObject& tree : gTrees) {
        const glm::vec3 half = tree.scale * 0.5f + glm::vec3(treePadding);
        const float hit = rayBoxDistance(target, backwards,
            tree.position - half, tree.position + half);
        if (hit >= 0.0f && hit < wanted) {
            wanted = hit;
        }
    }
    wanted = std::clamp(wanted, std::min(minimumDistance, gCamera.distance),
        gCamera.distance);

    if (gCameraCurrentDistance < 0.0f || wanted < gCameraCurrentDistance) {
        gCameraCurrentDistance = wanted;
    } else {
        gCameraCurrentDistance += (wanted - gCameraCurrentDistance)
            * std::min(1.0f, 6.0f * deltaTime);
    }
}

void drawFullscreenTriangle()
{
    glBindVertexArray(gPost.fullscreenVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

std::array<std::uint8_t, 7> hudGlyph(char character)
{
    switch (character) {
    case 'D': return {0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E};
    case 'a': return {0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F, 0x00};
    case 'c': return {0x00, 0x0F, 0x10, 0x10, 0x10, 0x0F, 0x00};
    case 'd': return {0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F};
    case 'e': return {0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0F, 0x00};
    case 'i': return {0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E};
    case 'l': return {0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case 'm': return {0x00, 0x1A, 0x15, 0x15, 0x15, 0x15, 0x00};
    case 'n': return {0x00, 0x1E, 0x11, 0x11, 0x11, 0x11, 0x00};
    case 'r': return {0x00, 0x16, 0x19, 0x10, 0x10, 0x10, 0x00};
    case 's': return {0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E, 0x00};
    case 't': return {0x04, 0x04, 0x1F, 0x04, 0x04, 0x05, 0x02};
    case 'v': return {0x00, 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x04};
    case 'w': return {0x00, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A};
    case ':': return {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00};
    case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
    case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
    case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
    case '2': return {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F};
    case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
    case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
    case '5': return {0x1F, 0x10, 0x10, 0x1E, 0x01, 0x01, 0x1E};
    case '6': return {0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E};
    case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
    case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
    case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E};
    default: return {};
    }
}

void appendHudRectangle(std::vector<glm::vec2>& vertices,
    float x, float y, float width, float height)
{
    const float left = 2.0f * x / gFramebufferWidth - 1.0f;
    const float right = 2.0f * (x + width) / gFramebufferWidth - 1.0f;
    const float top = 1.0f - 2.0f * y / gFramebufferHeight;
    const float bottom = 1.0f - 2.0f * (y + height) / gFramebufferHeight;
    vertices.insert(vertices.end(), {
        {left, top}, {left, bottom}, {right, bottom},
        {left, top}, {right, bottom}, {right, top}});
}

void drawHudVertices(const std::vector<glm::vec2>& vertices,
    const glm::vec4& color)
{
    if (vertices.empty()) {
        return;
    }
    glUniform4fv(gHud.color, 1, glm::value_ptr(color));
    glBindBuffer(GL_ARRAY_BUFFER, gHud.vbo);
    glBufferData(GL_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(vertices.size() * sizeof(glm::vec2)),
        vertices.data(), GL_DYNAMIC_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vertices.size()));
}

void renderDistanceHud()
{
    const double halfMeterSteps = std::floor(gDistanceTravelled * 2.0 + 1e-6);
    std::ostringstream label;
    label << "Distance travelled: " << std::fixed << std::setprecision(1)
          << halfMeterSteps * 0.5 << " m";
    const std::string text = label.str();

    constexpr float scale = 2.0f;
    constexpr float margin = 16.0f;
    const float textWidth =
        (static_cast<float>(text.size() * 6 - 1)) * scale;
    const float panelWidth = textWidth + margin;
    const float panelHeight = 7.0f * scale + margin;
    const float panelX = std::max(
        margin, static_cast<float>(gFramebufferWidth) - panelWidth - margin);
    const float panelY = margin;

    std::vector<glm::vec2> background;
    appendHudRectangle(background, panelX, panelY, panelWidth, panelHeight);
    std::vector<glm::vec2> glyphs;
    for (std::size_t index = 0; index < text.size(); ++index) {
        const auto rows = hudGlyph(text[index]);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            int runStart = -1;
            for (int column = 0; column <= 5; ++column) {
                const bool set = column < 5
                    && (rows[row] & (1u << (4 - column))) != 0;
                if (set && runStart < 0) {
                    runStart = column;
                } else if (!set && runStart >= 0) {
                    const float x = panelX + margin * 0.5f
                        + (static_cast<float>(index * 6)
                            + static_cast<float>(runStart)) * scale;
                    const float y = panelY + margin * 0.5f
                        + static_cast<float>(row) * scale;
                    appendHudRectangle(glyphs, x, y,
                        static_cast<float>(column - runStart) * scale, scale);
                    runStart = -1;
                }
            }
        }
    }

    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(gHud.program);
    glBindVertexArray(gHud.vao);
    drawHudVertices(background, {0.02f, 0.04f, 0.06f, 0.72f});
    drawHudVertices(glyphs, {0.90f, 0.96f, 1.0f, 0.98f});
    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
}

void renderPostProcessing(const glm::mat4& projection)
{
    glDisable(GL_DEPTH_TEST);
    glViewport(0, 0, gPost.halfWidth, gPost.halfHeight);

    glBindFramebuffer(GL_FRAMEBUFFER, gPost.aoFramebuffer);
    glUseProgram(gPost.aoProgram);
    glUniform1i(gPost.aoDepth, 0);
    glUniform1i(gPost.aoNormal, 1);
    glUniformMatrix4fv(gPost.aoInverseProjection, 1, GL_FALSE,
        glm::value_ptr(glm::inverse(projection)));
    glUniform2f(gPost.aoFullResolutionTexelSize,
        1.0f / gFramebufferWidth, 1.0f / gFramebufferHeight);
    glUniform1f(gPost.aoProjectionScale,
        gFramebufferHeight / (2.0f * std::tan(glm::radians(gCamera.fov) * 0.5f)));
    glUniform1f(gPost.aoRadius, 0.75f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, gPost.sceneDepth);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, gPost.sceneNormal);
    drawFullscreenTriangle();

    glBindFramebuffer(GL_FRAMEBUFFER, gPost.bloomFramebuffer);
    glUseProgram(gPost.bloomProgram);
    glUniform1i(gPost.bloomImage, 0);
    glUniform1i(gPost.bloomExtractHighlights, GL_TRUE);
    glUniform2f(gPost.bloomTexelSize,
        1.0f / gPost.width, 1.0f / gPost.height);
    glUniform2f(gPost.bloomDirection, 0.0f, 0.0f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, gPost.sceneColor);
    drawFullscreenTriangle();

    glUniform1i(gPost.bloomExtractHighlights, GL_FALSE);
    glUniform2f(gPost.bloomTexelSize,
        1.0f / gPost.halfWidth, 1.0f / gPost.halfHeight);
    GLuint blurSource = gPost.bloomTexture;
    bool horizontal = true;
    constexpr int blurPasses = 8;
    for (int pass = 0; pass < blurPasses; ++pass) {
        const std::size_t target = static_cast<std::size_t>(pass % 2);
        glBindFramebuffer(GL_FRAMEBUFFER, gPost.blurFramebuffers[target]);
        glUniform2f(gPost.bloomDirection,
            horizontal ? 1.0f : 0.0f, horizontal ? 0.0f : 1.0f);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, blurSource);
        drawFullscreenTriangle();
        blurSource = gPost.blurTextures[target];
        horizontal = !horizontal;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, gFramebufferWidth, gFramebufferHeight);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(gPost.compositeProgram);
    glUniform1i(gPost.compositeScene, 0);
    glUniform1i(gPost.compositeAo, 1);
    glUniform1i(gPost.compositeBloom, 2);
    glUniform1f(gPost.bloomStrength, 0.8f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, gPost.sceneColor);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, gPost.aoTexture);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, blurSource);
    drawFullscreenTriangle();
    glEnable(GL_DEPTH_TEST);
}

bool puddleNearby(float distance)
{
    for (const Puddle& puddle : gPuddles) {
        if (glm::distance(puddle.center, gCharacterPosition) < distance + puddle.radius) {
            return true;
        }
    }
    return false;
}

// Draws every nearby puddle into the scene framebuffer. Reflection and
// refraction textures must already be filled for this frame.
void drawPuddles(const glm::mat4& viewProjection, const glm::mat3& viewNormalMatrix,
    const glm::vec3& cameraPosition)
{
    glUseProgram(gWaterProgram.id);
    glUniformMatrix4fv(gWaterProgram.viewProjection, 1, GL_FALSE,
        glm::value_ptr(viewProjection));
    glUniformMatrix3fv(gWaterProgram.viewNormalMatrix, 1, GL_FALSE,
        glm::value_ptr(viewNormalMatrix));
    glUniform3fv(gWaterProgram.cameraPosition, 1, glm::value_ptr(cameraPosition));
    glUniform3fv(gWaterProgram.lightDirection, 1, glm::value_ptr(sunDirection()));
    glUniform3f(gWaterProgram.fogColor, 0.49f, 0.68f, 0.82f);
    glUniform1f(gWaterProgram.fogStart, 24.0f);
    glUniform1f(gWaterProgram.fogEnd, 60.0f);
    glUniform1f(gWaterProgram.time, gWaterTime);
    glUniform2fv(gWaterProgram.characterPosition, 1, glm::value_ptr(gCharacterPosition));
    glUniform1f(gWaterProgram.walkAmount, gCharacterWalkAmount);
    glUniform1i(gWaterProgram.reflection, 0);
    glUniform1i(gWaterProgram.refraction, 1);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, gPost.reflectionColor);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, gPost.refractionColor);

    // Soft edges blend into the ground (colour attachment only; the normal
    // attachment is simply overwritten with the water's normal).
    glEnablei(GL_BLEND, 0);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(gPuddleQuad.vao);
    for (const Puddle& puddle : gPuddles) {
        if (glm::distance(puddle.center, gCharacterPosition) > kPuddleDrawDistance) {
            continue;
        }
        glm::mat4 model = glm::translate(glm::mat4(1.0f),
            glm::vec3(puddle.center.x, kPuddleHeight, puddle.center.y));
        model = glm::scale(model, glm::vec3(puddle.radius * 2.0f, 1.0f, puddle.radius * 2.0f));
        glUniformMatrix4fv(gWaterProgram.model, 1, GL_FALSE, glm::value_ptr(model));
        glUniform1f(gWaterProgram.seed, puddle.seed);
        glDrawElements(GL_TRIANGLES, gPuddleQuad.indexCount, GL_UNSIGNED_INT, nullptr);
    }
    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisablei(GL_BLEND, 0);
}

void renderFrame()
{
    const glm::vec3 lightDirection = -sunDirection();
    const glm::vec3 shadowTarget(
        gCharacterPosition.x, 0.0f, gCharacterPosition.y);
    const glm::mat4 lightView = glm::lookAt(
        shadowTarget - lightDirection * 30.0f, shadowTarget,
        glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::mat4 lightProjection = glm::ortho(
        -21.0f, 21.0f, -21.0f, 21.0f, 1.0f, 65.0f);
    const glm::mat4 lightViewProjection = lightProjection * lightView;
    const glm::vec3 cameraTarget = followCameraTarget();
    const glm::vec3 cameraPosition =
        cameraTarget - followCameraForward() * gCameraCurrentDistance;
    const glm::mat4 view = glm::lookAt(
        cameraPosition, cameraTarget, glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::mat4 projection = glm::perspective(
        glm::radians(gCamera.fov),
        static_cast<float>(gFramebufferWidth) / gFramebufferHeight,
        0.1f, 75.0f);

    glViewport(0, 0, kShadowSize, kShadowSize);
    glBindFramebuffer(GL_FRAMEBUFFER, gShadowFramebuffer);
    glClear(GL_DEPTH_BUFFER_BIT);
    glUseProgram(gDepthProgram.id);
    renderSceneObjects(gDepthProgram, true, lightViewProjection);

    const GLfloat skyColor[] = {0.49f, 0.68f, 0.82f, 1.0f};
    const GLfloat clearNormal[] = {0.0f, 0.0f, 1.0f, 1.0f};
    const glm::mat4 viewProjection = projection * view;
    const glm::mat3 viewNormalMatrix(view);

    // Uniforms shared by the reflection pass and the main pass.
    glUseProgram(gSceneProgram.id);
    glUniformMatrix4fv(gSceneProgram.lightViewProjection, 1, GL_FALSE,
        glm::value_ptr(lightViewProjection));
    glUniformMatrix3fv(gSceneProgram.viewNormalMatrix, 1, GL_FALSE,
        glm::value_ptr(viewNormalMatrix));
    glUniform3fv(gSceneProgram.cameraPosition, 1, glm::value_ptr(cameraPosition));
    glUniform3fv(gSceneProgram.lightDirection, 1, glm::value_ptr(-lightDirection));
    glUniform3f(gSceneProgram.fogColor, 0.49f, 0.68f, 0.82f);
    glUniform1f(gSceneProgram.fogStart, 24.0f);
    glUniform1f(gSceneProgram.fogEnd, 60.0f);
    glUniform1i(gSceneProgram.texture, 0);
    glUniform1i(gSceneProgram.shadowMap, 1);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, gShadowTexture);

    // 1. Puddle reflection: the scene mirrored in the ground plane (y = 0).
    // Rendering with viewProjection * mirror puts every reflected point
    // exactly where it appears in the water, so the water shader samples
    // this texture at its own screen position.
    const bool puddlesVisible = puddleNearby(kReflectionDistance);
    if (puddlesVisible) {
        const glm::mat4 mirror = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, -1.0f, 1.0f));
        const glm::mat4 reflectedViewProjection = viewProjection * mirror;
        glBindFramebuffer(GL_FRAMEBUFFER, gPost.reflectionFramebuffer);
        glViewport(0, 0, gPost.halfWidth, gPost.halfHeight);
        glClearBufferfv(GL_COLOR, 0, skyColor);
        glClear(GL_DEPTH_BUFFER_BIT);
        glUniformMatrix4fv(gSceneProgram.viewProjection, 1, GL_FALSE,
            glm::value_ptr(reflectedViewProjection));
        glFrontFace(GL_CW);   // the mirror reverses triangle winding
        renderSceneObjects(gSceneProgram, false, lightViewProjection, true);
        glFrontFace(GL_CCW);
    }

    // 2. Main scene.
    glBindFramebuffer(GL_FRAMEBUFFER, gPost.sceneFramebuffer);
    glViewport(0, 0, gPost.width, gPost.height);
    glClearBufferfv(GL_COLOR, 0, skyColor);
    glClearBufferfv(GL_COLOR, 1, clearNormal);
    glClear(GL_DEPTH_BUFFER_BIT);
    glUseProgram(gSceneProgram.id);
    glUniformMatrix4fv(gSceneProgram.viewProjection, 1, GL_FALSE,
        glm::value_ptr(viewProjection));
    renderSceneObjects(gSceneProgram, false, lightViewProjection);

    // 3. Puddles: copy the scene colour for refraction (a shader can't read
    // the texture it is drawing into), then draw the water on top.
    if (puddlesVisible) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, gPost.sceneFramebuffer);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, gPost.refractionFramebuffer);
        glBlitFramebuffer(0, 0, gPost.width, gPost.height,
            0, 0, gPost.width, gPost.height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, gPost.sceneFramebuffer);
        drawPuddles(viewProjection, viewNormalMatrix, cameraPosition);
    }

    renderPostProcessing(projection);
    renderDistanceHud();
}

void destroyMesh(GpuMesh& mesh)
{
    glDeleteBuffers(1, &mesh.ebo);
    glDeleteBuffers(1, &mesh.vbo);
    glDeleteVertexArrays(1, &mesh.vao);
}

void cleanup()
{
    destroyMesh(gCube);
    destroyMesh(gCharacter);
    destroyMesh(gSun);
    destroyMesh(gTrailMesh);
    for (Model& model : gTreeModels) {
        for (ModelPart& part : model.parts) {
            destroyMesh(part.mesh);
        }
    }
    for (Model& model : gForestPropModels) {
        for (ModelPart& part : model.parts) {
            destroyMesh(part.mesh);
        }
    }
    glDeleteProgram(gSceneProgram.id);
    glDeleteProgram(gDepthProgram.id);
    glDeleteProgram(gPost.aoProgram);
    glDeleteProgram(gPost.bloomProgram);
    glDeleteProgram(gPost.compositeProgram);
    glDeleteTextures(1, &gGroundTexture);
    glDeleteTextures(1, &gWallTexture);
    glDeleteTextures(1, &gSunTexture);
    glDeleteTextures(1, &gSkinTexture);
    glDeleteTextures(1, &gShadowTexture);
    glDeleteTextures(1, &gPost.sceneColor);
    glDeleteTextures(1, &gPost.sceneNormal);
    glDeleteTextures(1, &gPost.sceneDepth);
    glDeleteTextures(1, &gPost.aoTexture);
    glDeleteTextures(1, &gPost.bloomTexture);
    glDeleteTextures(static_cast<GLsizei>(gPost.blurTextures.size()),
        gPost.blurTextures.data());
    glDeleteFramebuffers(1, &gShadowFramebuffer);
    glDeleteFramebuffers(1, &gPost.sceneFramebuffer);
    glDeleteFramebuffers(1, &gPost.aoFramebuffer);
    glDeleteFramebuffers(1, &gPost.bloomFramebuffer);
    glDeleteFramebuffers(static_cast<GLsizei>(gPost.blurFramebuffers.size()),
        gPost.blurFramebuffers.data());
    glDeleteVertexArrays(1, &gPost.fullscreenVao);
    destroyMesh(gPuddleQuad);
    glDeleteProgram(gWaterProgram.id);
    glDeleteProgram(gHud.program);
    glDeleteBuffers(1, &gHud.vbo);
    glDeleteVertexArrays(1, &gHud.vao);
    glDeleteTextures(1, &gPost.reflectionColor);
    glDeleteTextures(1, &gPost.reflectionDepth);
    glDeleteTextures(1, &gPost.refractionColor);
    glDeleteFramebuffers(1, &gPost.reflectionFramebuffer);
    glDeleteFramebuffers(1, &gPost.refractionFramebuffer);
}

} // namespace

int main()
{
    try {
        if (glfwInit() != GLFW_TRUE) {
            throw std::runtime_error("GLFW initialization failed.");
        }
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

        gWindow = glfwCreateWindow(
            kWindowWidth, kWindowHeight, "CG Showcase | OpenGL 3.3", nullptr, nullptr);
        if (gWindow == nullptr) {
            glfwTerminate();
            throw std::runtime_error("Could not create an OpenGL 3.3 window.");
        }
        glfwMakeContextCurrent(gWindow);
        glfwSwapInterval(1);
        if (gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress)) == 0) {
            glfwDestroyWindow(gWindow);
            glfwTerminate();
            throw std::runtime_error("Could not load OpenGL functions.");
        }

        glfwSetFramebufferSizeCallback(gWindow, framebufferSizeCallback);
        glfwSetCursorPosCallback(gWindow, mouseCallback);
        glfwSetScrollCallback(gWindow, scrollCallback);
        glfwSetKeyCallback(gWindow, keyCallback);
        glfwSetInputMode(gWindow, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        glfwGetFramebufferSize(gWindow, &gFramebufferWidth, &gFramebufferHeight);
        glViewport(0, 0, gFramebufferWidth, gFramebufferHeight);

        glEnable(GL_DEPTH_TEST);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        glFrontFace(GL_CCW);

        gSceneProgram = createSceneProgram();
        gDepthProgram = createDepthProgram();
        gWaterProgram = createWaterProgram();
        createPostProcessingResources();
        createHudResources();
        loadCharacterSkin();   // before createMeshes: the UVs use the skin size
        createMeshes();
        gGroundTexture = createProceduralTexture(true);
        gWallTexture = createProceduralTexture(false);
        gSunTexture = createSunTexture();
        createShadowBuffer();
        loadTreeModels();
        loadForestPropModels();
        updateForestChunks();
        recordTrailPosition();
        updateTrailMesh();

        std::cout << "OpenGL " << glGetString(GL_VERSION)
                  << " | Arrows move/turn character | A/D + mouse turn character"
                  << " | R recentres camera | Space pauses animation\n";

        double lastFrame = glfwGetTime();
        double fpsWindowStart = lastFrame;
        int framesInWindow = 0;
        while (glfwWindowShouldClose(gWindow) == GLFW_FALSE) {
            const double now = glfwGetTime();
            const float deltaTime = static_cast<float>(
                std::clamp(now - lastFrame, 0.0, 0.05));
            lastFrame = now;
            updateCamera(deltaTime);
            updateCharacter(deltaTime);
            updateForestChunks();
            if (gAnimating) {
                gWaterTime += deltaTime;   // ripples pause with Space
            }
            recordTrailPosition();
            updateFollowCamera(deltaTime);
            updateTrailMesh();
            renderFrame();
            glfwSwapBuffers(gWindow);
            glfwPollEvents();

            ++framesInWindow;
            const double elapsed = now - fpsWindowStart;
            if (elapsed >= 0.5) {
                const int fps = static_cast<int>(framesInWindow / elapsed);
                std::ostringstream title;
                title << "CG Showcase | OpenGL 3.3 | " << fps << " FPS"
                      << " | cam " << static_cast<int>(gCameraCurrentDistance * 10.0f) / 10.0f
                      << "m, pitch " << static_cast<int>(gCamera.pitch)
                      << (gAnimating ? "" : " | paused");
                glfwSetWindowTitle(gWindow, title.str().c_str());
                framesInWindow = 0;
                fpsWindowStart = now;
            }
        }

        cleanup();
        glfwDestroyWindow(gWindow);
        glfwTerminate();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "cg_showcase: " << error.what() << '\n';
        if (gWindow != nullptr) {
            glfwDestroyWindow(gWindow);
        }
        glfwTerminate();
        return 1;
    }
}