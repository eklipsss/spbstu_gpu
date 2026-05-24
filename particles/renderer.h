#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>

#include <string>
#include <vector>

#include "geometry.h"
#include "particles.h"

enum KeyCode
{
    KEY_ESCAPE = VK_ESCAPE,
    KEY_1 = '1',
    KEY_2 = '2',
    KEY_3 = '3',
    KEY_4 = '4',
    KEY_W = 'W',
    KEY_A = 'A',
    KEY_S = 'S',
    KEY_D = 'D',
    KEY_Q = 'Q',
    KEY_E = 'E',
    KEY_R = 'R',
    KEY_F = 'F',
    KEY_T = 'T',
    KEY_G = 'G',
    KEY_P = 'P'
};

class Renderer
{
public:
    Renderer() = default;
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool initialize(HWND hwnd, int width, int height);
    void terminate();
    void resize(HWND hwnd);

    bool isKeyDown(int virtualKey) const;
    void setTitle(const std::string& title);

    void render(SceneObjects& scene, const Emitter& emitter, const std::vector<ParticleSnapshot>& particles, float particleRadius,
        float timeLeft, int score, int targetScore, const std::string& selectedName);

private:
    HWND hwnd = nullptr;
    int width = 1280;
    int height = 720;

    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    IDXGISwapChain* swapChain = nullptr;
    ID3D11RenderTargetView* renderTargetView = nullptr;
    ID3D11Texture2D* depthStencilTexture = nullptr;
    ID3D11DepthStencilView* depthStencilView = nullptr;

    ID3D11InputLayout* InputLayout = nullptr;
    ID3D11InputLayout* particleInputLayout = nullptr;
    ID3D11VertexShader* sceneVertexShader = nullptr;
    ID3D11VertexShader* particleVertexShader = nullptr;
    ID3D11PixelShader* pixelShader = nullptr;

    ID3D11Buffer* constantBuffer = nullptr;
    ID3D11Buffer* particleBaseVertexBuffer = nullptr;
    ID3D11Buffer* particleInstanceBuffer = nullptr;
    ID3D11Buffer* lineVertexBuffer = nullptr;
    ID3D11Buffer* meshVertexBuffer = nullptr;
    size_t particleInstanceCapacity = 0;
    size_t lineVertexCapacity = 0;
    size_t meshVertexCapacity = 0;

    ID3D11RasterizerState* rasterizerState = nullptr;
    ID3D11DepthStencilState* depthState = nullptr;
    ID3D11BlendState* blendState = nullptr;

    bool initDevice();
    bool initRenderTargets();
    bool initBufferShader();
    bool initParticleBaseBuffer();
    bool initStates();
    bool initConstantBuffer();
    bool initImGui();
    void shutdownImGui();
    void renderImGui(SceneObjects& scene, float timeLeft, int score, int targetScore, const std::string& selectedName);
    void releaseRenderTargets();

    bool compileShaderFromFile(const std::wstring& path, const char* target, ID3DBlob** outBlob) const;

    void drawParticles(const std::vector<ParticleSnapshot>& particles);
    void drawSceneObjects(const SceneObjects& scene, const Emitter& emitter, int score, int targetScore);

    bool ensureDynamicVertexBuffer(ID3D11Buffer** buffer, size_t& capacity, size_t requiredBytes, size_t growUnitBytes);
    bool uploadDynamicVertexBuffer(ID3D11Buffer* buffer, const void* data, size_t bytes);
};
