#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef CG_SHADER_DIR
#define CG_SHADER_DIR "shaders"
#endif

namespace {

constexpr int kWindowWidth = 1280;
constexpr int kWindowHeight = 720;
constexpr int kShadowSize = 1024;
constexpr int kBoneCount = 9;
constexpr std::int64_t kCityChunkSize = 24;
constexpr int kCityChunkRadius = 3;
constexpr float kGroundSize = 512.0f;
constexpr float kGroundTextureTiling = 352.0f;
constexpr float kPi = 3.14159265359f;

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
};

struct Camera {
    float yaw = -90.0f;
    float pitch = -10.0f;
    float fov = 55.0f;
    float distance = 10.5f;

    glm::vec3 front() const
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
    GLint tint = -1;
    GLint tiling = -1;
    GLint textureOffset = -1;
    GLint emissive = -1;
};

GLFWwindow* gWindow = nullptr;
Camera gCamera;
GpuMesh gCube;
GpuMesh gCharacter;
Program gSceneProgram;
Program gDepthProgram;
GLuint gGroundTexture = 0;
GLuint gWallTexture = 0;
GLuint gShadowFramebuffer = 0;
GLuint gShadowTexture = 0;
std::vector<SceneObject> gBuildings;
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
bool gCityChunksInitialized = false;
double gLastMouseX = kWindowWidth * 0.5;
double gLastMouseY = kWindowHeight * 0.5;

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
    program.tint = uniform(program.id, "uTint");
    program.tiling = uniform(program.id, "uTextureTiling");
    program.textureOffset = uniform(program.id, "uTextureOffset");
    program.emissive = uniform(program.id, "uEmissive");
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

void createMeshes()
{
    std::vector<Vertex> cubeVertices;
    std::vector<std::uint32_t> cubeIndices;
    appendBox(cubeVertices, cubeIndices, glm::vec3(0), glm::vec3(1), 0);
    uploadMesh(gCube, cubeVertices, cubeIndices);

    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;
    appendBox(vertices, indices, {0.0f, 1.18f, 0.0f}, {0.78f, 0.82f, 0.38f}, 0);
    appendBox(vertices, indices, {0.0f, 1.86f, 0.0f}, {0.52f, 0.52f, 0.48f}, 0);
    appendBox(vertices, indices, {-0.39f, 1.22f, 0.0f}, {0.25f, 0.52f, 0.28f}, 1);
    appendBox(vertices, indices, {-0.39f, 0.76f, 0.0f}, {0.22f, 0.42f, 0.24f}, 2);
    appendBox(vertices, indices, {0.39f, 1.22f, 0.0f}, {0.25f, 0.52f, 0.28f}, 3);
    appendBox(vertices, indices, {0.39f, 0.76f, 0.0f}, {0.22f, 0.42f, 0.24f}, 4);
    appendBox(vertices, indices, {-0.21f, 0.56f, 0.0f}, {0.30f, 0.55f, 0.32f}, 5);
    appendBox(vertices, indices, {-0.21f, 0.20f, 0.02f}, {0.26f, 0.44f, 0.30f}, 6);
    appendBox(vertices, indices, {-0.21f, 0.035f, -0.09f}, {0.30f, 0.13f, 0.48f}, 6);
    appendBox(vertices, indices, {0.21f, 0.56f, 0.0f}, {0.30f, 0.55f, 0.32f}, 7);
    appendBox(vertices, indices, {0.21f, 0.20f, 0.02f}, {0.26f, 0.44f, 0.30f}, 8);
    appendBox(vertices, indices, {0.21f, 0.035f, -0.09f}, {0.30f, 0.13f, 0.48f}, 8);
    uploadMesh(gCharacter, vertices, indices);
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

void updateCityChunks()
{
    const std::int64_t centerX = static_cast<std::int64_t>(std::floor(
        static_cast<double>(gCharacterPosition.x) / kCityChunkSize));
    const std::int64_t centerZ = static_cast<std::int64_t>(std::floor(
        static_cast<double>(gCharacterPosition.y) / kCityChunkSize));
    if (gCityChunksInitialized
        && centerX == gLoadedChunkX && centerZ == gLoadedChunkZ) {
        return;
    }

    gBuildings.clear();
    for (int chunkXOffset = -kCityChunkRadius;
         chunkXOffset <= kCityChunkRadius; ++chunkXOffset) {
        for (int chunkZOffset = -kCityChunkRadius;
             chunkZOffset <= kCityChunkRadius; ++chunkZOffset) {
            const std::int64_t chunkX = centerX + chunkXOffset;
            const std::int64_t chunkZ = centerZ + chunkZOffset;
            const std::uint32_t seed =
                static_cast<std::uint32_t>(chunkX) * 0x9E3779B9u
                ^ static_cast<std::uint32_t>(chunkZ) * 0x85EBCA6Bu;
            std::mt19937 random(seed);
            std::uniform_real_distribution<float> height(2.2f, 6.4f);
            std::uniform_real_distribution<float> width(3.0f, 4.4f);
            std::uniform_real_distribution<float> shade(0.78f, 1.12f);
            const float chunkOriginX =
                static_cast<float>(chunkX) * static_cast<float>(kCityChunkSize);
            const float chunkOriginZ =
                static_cast<float>(chunkZ) * static_cast<float>(kCityChunkSize);

            for (int xSlot = 0; xSlot < 2; ++xSlot) {
                for (int zSlot = 0; zSlot < 2; ++zSlot) {
                    const float h = height(random);
                    const float w = width(random);
                    const float d = width(random);
                    const float tint = shade(random);
                    gBuildings.push_back({
                        {chunkOriginX + (xSlot == 0 ? 6.0f : 18.0f),
                            h * 0.5f,
                            chunkOriginZ + (zSlot == 0 ? 6.0f : 18.0f)},
                        {w, h, d},
                        {tint, tint * 0.94f, tint * 0.84f},
                        std::max(w, d) * 0.65f,
                        1
                    });
                }
            }
        }
    }
    gLoadedChunkX = centerX;
    gLoadedChunkZ = centerZ;
    gCityChunksInitialized = true;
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

void setBoneMatrices(const Program& program,
    const std::array<glm::mat4, kBoneCount>& bones)
{
    glUniformMatrix4fv(program.bones, kBoneCount, GL_FALSE,
        glm::value_ptr(bones[0]));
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

void drawCharacter(const Program& program, const glm::mat4& model,
    const std::array<glm::mat4, kBoneCount>& bones, bool shadowPass)
{
    glUniformMatrix4fv(program.model, 1, GL_FALSE, glm::value_ptr(model));
    glUniform1i(program.skinned, GL_TRUE);
    setBoneMatrices(program, bones);
    if (!shadowPass) {
        const glm::mat3 normalMatrix = glm::inverseTranspose(glm::mat3(model));
        glUniformMatrix3fv(program.normalMatrix, 1, GL_FALSE,
            glm::value_ptr(normalMatrix));
        glUniform3f(program.tint, 0.82f, 0.96f, 1.0f);
        glUniform1f(program.tiling, 1.0f);
        glUniform2f(program.textureOffset, 0.0f, 0.0f);
        glUniform1f(program.emissive, 0.0f);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, gWallTexture);
    }
    glBindVertexArray(gCharacter.vao);
    glDrawElements(GL_TRIANGLES, gCharacter.indexCount, GL_UNSIGNED_INT, nullptr);
}

void renderSceneObjects(const Program& program, bool shadowPass,
    const glm::mat4& lightViewProjection, double time)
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
    drawCube(program, boxModel(ground), shadowPass, ground.texture,
        ground.tint, ground.textureTiling, 0.0f, groundTextureOffset);

    for (const SceneObject& building : gBuildings) {
        drawCube(program, boxModel(building), shadowPass, building.texture,
            building.tint, building.textureTiling);
    }

    const glm::vec3 beaconPosition(
        gCharacterPosition.x + std::sin(static_cast<float>(time) * 0.75f) * 3.1f,
        2.4f + std::sin(static_cast<float>(time) * 2.1f) * 0.28f,
        gCharacterPosition.y - 2.0f
            + std::cos(static_cast<float>(time) * 0.75f) * 1.8f);
    glm::mat4 beaconModel(1.0f);
    beaconModel = glm::translate(beaconModel, beaconPosition);
    beaconModel = glm::rotate(beaconModel, static_cast<float>(time) * 0.8f,
        glm::vec3(0.0f, 1.0f, 0.0f));
    beaconModel = glm::scale(beaconModel, glm::vec3(0.42f));
    drawCube(program, beaconModel, shadowPass, 1,
        {0.18f, 0.74f, 1.0f}, 1.0f, shadowPass ? 0.0f : 0.55f);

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
    gCamera.yaw += xOffset * sensitivity;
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
    if (glfwGetKey(gWindow, GLFW_KEY_A) == GLFW_PRESS) {
        gCamera.yaw += adjustment;
    }
    if (glfwGetKey(gWindow, GLFW_KEY_D) == GLFW_PRESS) {
        gCamera.yaw -= adjustment;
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
    const bool turnLeft = glfwGetKey(gWindow, GLFW_KEY_LEFT) == GLFW_PRESS;
    const bool turnRight = glfwGetKey(gWindow, GLFW_KEY_RIGHT) == GLFW_PRESS;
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
        gCharacterPosition += forward * (movement * 3.5f * deltaTime);
    }

    const float targetWalkAmount = gAnimating && moving ? 1.0f : 0.0f;
    gCharacterWalkAmount += std::clamp(
        targetWalkAmount - gCharacterWalkAmount,
        -6.0f * deltaTime, 6.0f * deltaTime);
    if (gAnimating) {
        gCharacterPhase += deltaTime * (moving ? 5.0f : 1.0f);
    }
}

void renderFrame(double time)
{
    const glm::vec3 lightDirection = glm::normalize(glm::vec3(-0.55f, -1.0f, -0.42f));
    const glm::vec3 shadowTarget(
        gCharacterPosition.x, 0.0f, gCharacterPosition.y);
    const glm::mat4 lightView = glm::lookAt(
        shadowTarget - lightDirection * 30.0f, shadowTarget,
        glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::mat4 lightProjection = glm::ortho(
        -21.0f, 21.0f, -21.0f, 21.0f, 1.0f, 65.0f);
    const glm::mat4 lightViewProjection = lightProjection * lightView;
    const glm::vec3 cameraTarget(
        gCharacterPosition.x, 0.95f, gCharacterPosition.y);
    // Chase camera: gCamera.yaw is now an orbit offset relative to the
    // character's heading, so the view turns with the character and the
    // arrow keys always mean "its left/right/forward/back".
    Camera followCamera = gCamera;
    followCamera.yaw -= glm::degrees(gCharacterYaw);
    const glm::vec3 cameraPosition =
        cameraTarget - followCamera.front() * gCamera.distance;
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
    renderSceneObjects(gDepthProgram, true, lightViewProjection, time);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, gFramebufferWidth, gFramebufferHeight);
    glClearColor(0.49f, 0.68f, 0.82f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(gSceneProgram.id);
    const glm::mat4 viewProjection = projection * view;
    glUniformMatrix4fv(gSceneProgram.viewProjection, 1, GL_FALSE,
        glm::value_ptr(viewProjection));
    glUniformMatrix4fv(gSceneProgram.lightViewProjection, 1, GL_FALSE,
        glm::value_ptr(lightViewProjection));
    glUniform3fv(gSceneProgram.cameraPosition, 1, glm::value_ptr(cameraPosition));
    glUniform3fv(gSceneProgram.lightDirection, 1, glm::value_ptr(-lightDirection));
    glUniform1i(gSceneProgram.texture, 0);
    glUniform1i(gSceneProgram.shadowMap, 1);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, gShadowTexture);
    renderSceneObjects(gSceneProgram, false, lightViewProjection, time);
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
    glDeleteProgram(gSceneProgram.id);
    glDeleteProgram(gDepthProgram.id);
    glDeleteTextures(1, &gGroundTexture);
    glDeleteTextures(1, &gWallTexture);
    glDeleteTextures(1, &gShadowTexture);
    glDeleteFramebuffers(1, &gShadowFramebuffer);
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
        createMeshes();
        gGroundTexture = createProceduralTexture(true);
        gWallTexture = createProceduralTexture(false);
        createShadowBuffer();
        updateCityChunks();

        std::cout << "OpenGL " << glGetString(GL_VERSION)
                  << " | Arrows move/turn character | WASD + mouse orbit camera"
                  << " | R recentres camera | Space pauses animation\n";

        double lastFrame = glfwGetTime();
        double fpsWindowStart = lastFrame;
        int framesInWindow = 0;
        double animationTime = 0.0;
        while (glfwWindowShouldClose(gWindow) == GLFW_FALSE) {
            const double now = glfwGetTime();
            const float deltaTime = static_cast<float>(
                std::clamp(now - lastFrame, 0.0, 0.05));
            lastFrame = now;
            updateCamera(deltaTime);
            updateCharacter(deltaTime);
            updateCityChunks();
            if (gAnimating) {
                animationTime += deltaTime;
            }
            renderFrame(animationTime);
            glfwSwapBuffers(gWindow);
            glfwPollEvents();

            ++framesInWindow;
            const double elapsed = now - fpsWindowStart;
            if (elapsed >= 0.5) {
                const int fps = static_cast<int>(framesInWindow / elapsed);
                std::ostringstream title;
                title << "CG Showcase | OpenGL 3.3 | " << fps << " FPS"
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