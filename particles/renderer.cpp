#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "renderer.h"
#include <dxgi.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <DirectXMath.h>
#include "imgui.h"
#include "backends/imgui_impl_win32.h"
#include "backends/imgui_impl_dx11.h"

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")
#pragma comment(lib, "dxguid.lib")

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>


using namespace DirectX;

namespace
{

    constexpr int ParticleSphereStacks = 4;
    constexpr int ParticleSphereSlices = 8;
    constexpr int ParticleBaseVertexCount = ParticleSphereStacks * ParticleSphereSlices * 6;

    constexpr float SphereR = 0xAF / 255.0f;
    constexpr float SphereG = 0xEE / 255.0f;
    constexpr float SphereB = 0xEE / 255.0f;

    constexpr float Block1R = 0x46 / 255.0f;
    constexpr float Block1G = 0x82 / 255.0f;
    constexpr float Block1B = 0xB4 / 255.0f;

    constexpr float Block2R = 0xFA / 255.0f;
    constexpr float Block2G = 0x80 / 255.0f;
    constexpr float Block2B = 0x72 / 255.0f;

    constexpr float PlaneR = 0xFE / 255.0f;
    constexpr float PlaneG = 0xE1 / 255.0f;
    constexpr float PlaneB = 0x6C / 255.0f;

    constexpr float EmitterR = 119.0f / 255.0f;
    constexpr float EmitterG = 136.0f / 255.0f;
    constexpr float EmitterB = 153.0f / 255.0f;

    constexpr float BasketR = 220.0f / 255.0f;
    constexpr float BasketG = 20.0f / 255.0f;
    constexpr float BasketB = 60.0f / 255.0f;

    struct Vertex
    {
        float x, y, z;
        float r, g, b, a;
        float nx, ny, nz;
    };

    struct ParticleInstance
    {
        float x, y, z;
        int type;
    };

    struct SceneConstantBuffer
    {
        XMMATRIX mvp;
        float pointSize;
        XMFLOAT3 lightDir;
    };

    template <typename T>
    void safeRelease(T*& ptr)
    {
        if (ptr)
        {
            ptr->Release();
            ptr = nullptr;
        }
    }

    Vertex makeVertex(float3 p, float r, float g, float b, float a = 1.0f)
    {
        return Vertex{p.x, p.y, p.z, r, g, b, a, 0.0f, 0.0f, 0.0f};
    }

    Vertex makeVertexN(float3 p, float3 n, float r, float g, float b, float a = 1.0f)
    {
        n = normalize(n);
        return Vertex{p.x, p.y, p.z, r, g, b, a, n.x, n.y, n.z};
    }

    void addLine(std::vector<Vertex>& lines, float3 a, float3 b, float r, float g, float bl)
    {
        lines.push_back(makeVertex(a, r, g, bl));
        lines.push_back(makeVertex(b, r, g, bl));
    }

    std::string hresultToString(HRESULT hr)
    {
        std::ostringstream oss;
        oss << "HRESULT 0x" << std::hex << static_cast<unsigned long>(hr);
        return oss.str();
    }

    static XMMATRIX BuildViewMatrix(const XMFLOAT3& cameraPos, const XMFLOAT3& targetPos)
    {
        XMVECTOR eyePos = XMVectorSet(cameraPos.x, cameraPos.y, cameraPos.z, 1.0f);
        XMVECTOR focusPoint = XMVectorSet(targetPos.x, targetPos.y, targetPos.z, 1.0f);
        XMVECTOR upDir = XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
        return XMMatrixLookAtLH(eyePos, focusPoint, upDir);
    }

    static XMMATRIX BuildProjectionMatrix(float aspect, float nearZ, float farZ)
    {
        return XMMatrixPerspectiveFovLH(XMConvertToRadians(50.0f), aspect, nearZ, farZ);
    }

    std::wstring shaderPath(const wchar_t* fileName)
    {
        return std::wstring(fileName);
    }

    void addTriangle(std::vector<Vertex>& mesh, float3 a, float3 na, float3 b, float3 nb, float3 c, float3 nc, float r, float g, float bl, float alpha)
    {
        mesh.push_back(makeVertexN(a, na, r, g, bl, alpha));
        mesh.push_back(makeVertexN(b, nb, r, g, bl, alpha));
        mesh.push_back(makeVertexN(c, nc, r, g, bl, alpha));
    }

    void addQuad(std::vector<Vertex>& mesh, float3 a, float3 b, float3 c, float3 d, float3 n, float r, float g, float bl, float alpha)
    {
        mesh.push_back(makeVertexN(a, n, r, g, bl, alpha));
        mesh.push_back(makeVertexN(b, n, r, g, bl, alpha));
        mesh.push_back(makeVertexN(c, n, r, g, bl, alpha));
        mesh.push_back(makeVertexN(a, n, r, g, bl, alpha));
        mesh.push_back(makeVertexN(c, n, r, g, bl, alpha));
        mesh.push_back(makeVertexN(d, n, r, g, bl, alpha));
    }

    void addBlock(std::vector<Vertex>& mesh, const Block& block, float r, float g, float bl, float alpha, bool openTop)
    {
        float3 c = block.center;
        float3 h = block.halfSize;
        float3 p000 = float3{c.x - h.x, c.y - h.y, c.z - h.z};
        float3 p100 = float3{c.x + h.x, c.y - h.y, c.z - h.z};
        float3 p110 = float3{c.x + h.x, c.y + h.y, c.z - h.z};
        float3 p010 = float3{c.x - h.x, c.y + h.y, c.z - h.z};
        float3 p001 = float3{c.x - h.x, c.y - h.y, c.z + h.z};
        float3 p101 = float3{c.x + h.x, c.y - h.y, c.z + h.z};
        float3 p111 = float3{c.x + h.x, c.y + h.y, c.z + h.z};
        float3 p011 = float3{c.x - h.x, c.y + h.y, c.z + h.z};

        addQuad(mesh, p000, p010, p110, p100, float3{0.0f, 0.0f, -1.0f}, r, g, bl, alpha);
        addQuad(mesh, p001, p101, p111, p011, float3{0.0f, 0.0f,  1.0f}, r, g, bl, alpha);
        addQuad(mesh, p000, p001, p011, p010, float3{-1.0f, 0.0f, 0.0f}, r, g, bl, alpha);
        addQuad(mesh, p100, p110, p111, p101, float3{ 1.0f, 0.0f, 0.0f}, r, g, bl, alpha);
        if (!openTop)
            addQuad(mesh, p010, p011, p111, p110, float3{0.0f,  1.0f, 0.0f}, r, g, bl, alpha);
        addQuad(mesh, p000, p100, p101, p001, float3{0.0f, -1.0f, 0.0f}, r, g, bl, alpha);
    }

    void addBlockLines(std::vector<Vertex>& lines, const Block& block, float r, float g, float b)
    {
        float3 c = block.center;
        float3 h = block.halfSize;
        float3 p[8] = {
            float3{c.x - h.x, c.y - h.y, c.z - h.z},
            float3{c.x + h.x, c.y - h.y, c.z - h.z},
            float3{c.x + h.x, c.y + h.y, c.z - h.z},
            float3{c.x - h.x, c.y + h.y, c.z - h.z},
            float3{c.x - h.x, c.y - h.y, c.z + h.z},
            float3{c.x + h.x, c.y - h.y, c.z + h.z},
            float3{c.x + h.x, c.y + h.y, c.z + h.z},
            float3{c.x - h.x, c.y + h.y, c.z + h.z}
        };
        int edges[12][2] = {
            {0,1}, {1,2}, {2,3}, {3,0},
            {4,5}, {5,6}, {6,7}, {7,4},
            {0,4}, {1,5}, {2,6}, {3,7}
        };
        for (auto& edge : edges)
            addLine(lines, p[edge[0]], p[edge[1]], r, g, b);
    }

    void addSphereFaces(std::vector<Vertex>& mesh, const Sphere& sphere)
    {
        constexpr int stacks = 10;
        constexpr int slices = 20;
        for (int stack = 0; stack < stacks; ++stack)
        {
            float phi0 = -XM_PIDIV2 + XM_PI * static_cast<float>(stack) / static_cast<float>(stacks);
            float phi1 = -XM_PIDIV2 + XM_PI * static_cast<float>(stack + 1) / static_cast<float>(stacks);
            for (int slice = 0; slice < slices; ++slice)
            {
                float th0 = XM_2PI * static_cast<float>(slice) / static_cast<float>(slices);
                float th1 = XM_2PI * static_cast<float>(slice + 1) / static_cast<float>(slices);
                auto sp = [&](float phi, float th) -> float3 {
                    float cp = std::cos(phi);
                    return float3{
                        sphere.center.x + sphere.radius * cp * std::cos(th),
                        sphere.center.y + sphere.radius * std::sin(phi),
                        sphere.center.z + sphere.radius * cp * std::sin(th)
                    };
                };
                float3 a = sp(phi0, th0);
                float3 b = sp(phi0, th1);
                float3 c = sp(phi1, th1);
                float3 d = sp(phi1, th0);
                addTriangle(mesh, a, a - sphere.center, b, b - sphere.center, c, c - sphere.center, SphereR, SphereG, SphereB, 1.0f);
                addTriangle(mesh, a, a - sphere.center, c, c - sphere.center, d, d - sphere.center, SphereR, SphereG, SphereB, 1.0f);
            }
        }
    }

    void addPlane(std::vector<Vertex>& mesh, std::vector<Vertex>& lines, const Plane& plane, float halfSize)
    {
        float3 n = normalize(plane.normal);
        float3 helper = std::fabs(n.y) < 0.9f ? float3{0.0f, 1.0f, 0.0f} : float3{1.0f, 0.0f, 0.0f};
        float3 u = normalize(cross(helper, n));
        float3 v = normalize(cross(n, u));

        float3 p0 = plane.point + u * (-halfSize) + v * (-halfSize);
        float3 p1 = plane.point + u * ( halfSize) + v * (-halfSize);
        float3 p2 = plane.point + u * ( halfSize) + v * ( halfSize);
        float3 p3 = plane.point + u * (-halfSize) + v * ( halfSize);

        addQuad(mesh, p0, p1, p2, p3, n, PlaneR, PlaneG, PlaneB, 1.0f);
        addLine(lines, p0, p1, PlaneR, PlaneG, PlaneB);
        addLine(lines, p1, p2, PlaneR, PlaneG, PlaneB);
        addLine(lines, p2, p3, PlaneR, PlaneG, PlaneB);
        addLine(lines, p3, p0, PlaneR, PlaneG, PlaneB);
    }

    void addGround(std::vector<Vertex>& mesh, std::vector<Vertex>& lines)
    {
        constexpr float groundHalfSize = 16.0f;
        constexpr float groundY = -16.05f;
        constexpr float groundR = 0.08f;
        constexpr float groundG = 0.09f;
        constexpr float groundB = 0.12f;

        float3 groundP0 = float3{-groundHalfSize, groundY, -groundHalfSize};
        float3 groundP1 = float3{ groundHalfSize, groundY, -groundHalfSize};
        float3 groundP2 = float3{ groundHalfSize, groundY,  groundHalfSize};
        float3 groundP3 = float3{-groundHalfSize, groundY,  groundHalfSize};

        addQuad(mesh, groundP0, groundP1, groundP2, groundP3, float3{0.0f, 1.0f, 0.0f}, groundR, groundG, groundB, 1.0f);
        addLine(lines, groundP0, groundP1, 0.18f, 0.18f, 0.22f);
        addLine(lines, groundP1, groundP2, 0.18f, 0.18f, 0.22f);
        addLine(lines, groundP2, groundP3, 0.18f, 0.18f, 0.22f);
        addLine(lines, groundP3, groundP0, 0.18f, 0.18f, 0.22f);
    }

    void addEmitter(std::vector<Vertex>& mesh, const Emitter& emitter)
    {
        Block emitterBlock{};
        emitterBlock.center = emitter.center;
        emitterBlock.halfSize = emitter.size * 0.5f;
        addBlock(mesh, emitterBlock, EmitterR, EmitterG, EmitterB, 1.0f, false);
    }

    Block makeBasketBlock(const Basket& basket)
    {
        Block basketBlock{};
        basketBlock.center = float3{
            (basket.minPoint.x + basket.maxPoint.x) * 0.5f,
            (basket.minPoint.y + basket.maxPoint.y) * 0.5f,
            (basket.minPoint.z + basket.maxPoint.z) * 0.5f
        };
        basketBlock.halfSize = float3{
            (basket.maxPoint.x - basket.minPoint.x) * 0.5f,
            (basket.maxPoint.y - basket.minPoint.y) * 0.5f,
            (basket.maxPoint.z - basket.minPoint.z) * 0.5f
        };
        return basketBlock;
    }

    void addBasketFill(std::vector<Vertex>& mesh, const Basket& basket, int score, int targetScore)
    {
        float fillRatio = 0.0f;
        if (targetScore > 0)
            fillRatio = std::clamp(static_cast<float>(score) / static_cast<float>(targetScore), 0.0f, 1.0f);

        if (fillRatio <= 0.0f)
            return;

        constexpr float inset = 0.12f;
        float minX = basket.minPoint.x + inset;
        float maxX = basket.maxPoint.x - inset;
        float minY = basket.minPoint.y + inset;
        float maxY = basket.minPoint.y + (basket.maxPoint.y - basket.minPoint.y - inset * 2.0f) * fillRatio;
        float minZ = basket.minPoint.z + inset;
        float maxZ = basket.maxPoint.z - inset;

        Block fillBasket{};
        fillBasket.center = float3{
            (minX + maxX) * 0.5f,
            (minY + maxY) * 0.5f,
            (minZ + maxZ) * 0.5f
        };
        fillBasket.halfSize = float3{
            std::max(0.01f, (maxX - minX) * 0.5f),
            std::max(0.01f, (maxY - minY) * 0.5f),
            std::max(0.01f, (maxZ - minZ) * 0.5f)
        };
        addBlock(mesh, fillBasket, 0.20f, 0.68f, 1.0f, 0.72f, false);
    }

    void addBasket(std::vector<Vertex>& mesh, std::vector<Vertex>& lines, const Basket& basket)
    {
        Block basketBlock = makeBasketBlock(basket);
        addBlock(mesh, basketBlock, BasketR, BasketG, BasketB, 1.0f, true);
        addBlockLines(lines, basketBlock, BasketR, BasketG, BasketB);
    }

    void buildSceneGeometry(std::vector<Vertex>& mesh, std::vector<Vertex>& lines, const SceneObjects& scene, const Emitter& emitter, int score, int targetScore)
    {
        addGround(mesh, lines);
        addEmitter(mesh, emitter);
        addSphereFaces(mesh, scene.sphere);
        addBlock(mesh, scene.block1, Block1R, Block1G, Block1B, 1.0f, false);
        addBlock(mesh, scene.block2, Block2R, Block2G, Block2B, 1.0f, false);
        addPlane(mesh, lines, scene.plane, PLANE_HALF_SIZE);
        addBasketFill(mesh, scene.basket, score, targetScore);
        addBasket(mesh, lines, scene.basket);
    }

} 


Renderer::~Renderer()
{
    terminate();
}

bool Renderer::initialize(HWND hwnd, int width, int height)
{
    this->hwnd = hwnd;
    this->width = width;
    this->height = height;

    if (!initDevice())
        return false;
    
    if (!initRenderTargets())
        return false;
    
    if (!initBufferShader())
        return false;
    
    if (!initParticleBaseBuffer())
        return false;
    
    if (!initStates())
        return false;
    
    if (!initConstantBuffer())
        return false;
    
    if (!initImGui()) 
        return false;

    return true;
}

bool Renderer::initDevice()
{
    HRESULT result = S_OK;

    IDXGIFactory* factory = nullptr;
    result = CreateDXGIFactory(__uuidof(IDXGIFactory), reinterpret_cast<void**>(&factory));
    if (FAILED(result))
    {
        std::cerr << "CreateDXGIFactory failed: " << hresultToString(result) << "\n";
        return false;
    }

    IDXGIAdapter* selectedAdapter = nullptr;
    IDXGIAdapter* adapter = nullptr;
    UINT adapterIndex = 0;
    while (factory->EnumAdapters(adapterIndex, &adapter) != DXGI_ERROR_NOT_FOUND)
    {
        DXGI_ADAPTER_DESC desc{};
        adapter->GetDesc(&desc);
        if (wcscmp(desc.Description, L"Microsoft Basic Render Driver") != 0)
        {
            selectedAdapter = adapter;
            break;
        }
        adapter->Release();
        adapter = nullptr;
        ++adapterIndex;
    }

    UINT flags = 0;
#ifdef _DEBUG
    flags |= D3D11_CREATE_DEVICE_DEBUG;
#endif

    D3D_FEATURE_LEVEL level{};
    D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_0 };

    result = D3D11CreateDevice(selectedAdapter, selectedAdapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
        nullptr, flags, levels, 1, D3D11_SDK_VERSION, &device, &level, &context);

#ifdef _DEBUG
    if (FAILED(result) && (flags & D3D11_CREATE_DEVICE_DEBUG))
    {
        flags &= ~D3D11_CREATE_DEVICE_DEBUG;
        result = D3D11CreateDevice(
            selectedAdapter, selectedAdapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
            nullptr, flags, levels, 1, D3D11_SDK_VERSION, &device, &level, &context);
    }
#endif

    if (SUCCEEDED(result))
    {
        DXGI_SWAP_CHAIN_DESC swapDesc{};
        swapDesc.BufferCount = 2;
        swapDesc.BufferDesc.Width = static_cast<UINT>(std::max(1, width));
        swapDesc.BufferDesc.Height = static_cast<UINT>(std::max(1, height));
        swapDesc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        swapDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        swapDesc.OutputWindow = hwnd;
        swapDesc.SampleDesc.Count = 1;
        swapDesc.SampleDesc.Quality = 0;
        swapDesc.Windowed = TRUE;
        swapDesc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        result = factory->CreateSwapChain(device, &swapDesc, &swapChain);
    }

    if (selectedAdapter) 
        selectedAdapter->Release();

    if (factory) 
        factory->Release();

    if (FAILED(result))
    {
        std::cerr << "Direct3D device/swapchain initialization failed: " << hresultToString(result) << "\n";
        terminate();
        return false;
    }

    return true;
}

bool Renderer::initRenderTargets()
{
    ID3D11Texture2D* backBuffer = nullptr;
    HRESULT hr = swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&backBuffer));
    if (FAILED(hr))
    {
        std::cerr << "SwapChain GetBuffer failed: " << hresultToString(hr) << "\n";
        return false;
    }

    hr = device->CreateRenderTargetView(backBuffer, nullptr, &renderTargetView);
    safeRelease(backBuffer);
    if (FAILED(hr))
    {
        std::cerr << "CreateRenderTargetView failed: " << hresultToString(hr) << "\n";
        return false;
    }

    D3D11_TEXTURE2D_DESC depthDesc{};
    depthDesc.Width = static_cast<UINT>(std::max(1, width));
    depthDesc.Height = static_cast<UINT>(std::max(1, height));
    depthDesc.MipLevels = 1;
    depthDesc.ArraySize = 1;
    depthDesc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    depthDesc.SampleDesc.Count = 1;
    depthDesc.BindFlags = D3D11_BIND_DEPTH_STENCIL;

    hr = device->CreateTexture2D(&depthDesc, nullptr, &depthStencilTexture);
    if (FAILED(hr))
    {
        std::cerr << "Create depth texture failed: " << hresultToString(hr) << "\n";
        return false;
    }

    hr = device->CreateDepthStencilView(depthStencilTexture, nullptr, &depthStencilView);
    if (FAILED(hr))
    {
        std::cerr << "CreateDepthStencilView failed: " << hresultToString(hr) << "\n";
        return false;
    }

    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<FLOAT>(std::max(1, width));
    vp.Height = static_cast<FLOAT>(std::max(1, height));
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    vp.TopLeftX = 0.0f;
    vp.TopLeftY = 0.0f;
    context->RSSetViewports(1, &vp);

    return true;
}

bool Renderer::compileShaderFromFile(const std::wstring& path, const char* target, ID3DBlob** outBlob) const
{
    UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_PACK_MATRIX_ROW_MAJOR;
#ifdef _DEBUG
    flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif

    ID3DBlob* errors = nullptr;
    HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
        "main", target, flags, 0, outBlob, &errors);

    if (FAILED(hr))
    {
        if (errors)
        {
            OutputDebugStringA(static_cast<const char*>(errors->GetBufferPointer()));
            std::cerr << static_cast<const char*>(errors->GetBufferPointer()) << "\n";
            errors->Release();
        }
        std::wcerr << L"D3DCompileFromFile failed for " << path << L"\n";
        return false;
    }
    if (errors) errors->Release();
        return true;
}

bool Renderer::initBufferShader()
{
    static const D3D11_INPUT_ELEMENT_DESC InputDesc[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 28, D3D11_INPUT_PER_VERTEX_DATA, 0}
    };

    static const D3D11_INPUT_ELEMENT_DESC particleInputDesc[] = {
        {"POSITION",     0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D11_INPUT_PER_VERTEX_DATA,   0},
        {"COLOR",        0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0},
        {"NORMAL",       0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 28, D3D11_INPUT_PER_VERTEX_DATA,   0},
        {"INSTANCEPOS",  0, DXGI_FORMAT_R32G32B32_FLOAT,    1, 0,  D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INSTANCETYPE", 0, DXGI_FORMAT_R32_SINT,           1, 12, D3D11_INPUT_PER_INSTANCE_DATA, 1}
    };

    ID3DBlob* VSCode = nullptr;
    if (!compileShaderFromFile(shaderPath(L"SceneVertex.vs"), "vs_5_0", &VSCode)) 
        return false;

    HRESULT hr = device->CreateVertexShader(VSCode->GetBufferPointer(), VSCode->GetBufferSize(), nullptr, &sceneVertexShader);
    if (FAILED(hr))
    {
        safeRelease(VSCode);
        std::cerr << "CreateVertexShader SceneVertex failed: " << hresultToString(hr) << "\n";
        return false;
    }

    hr = device->CreateInputLayout(InputDesc, 3, VSCode->GetBufferPointer(), VSCode->GetBufferSize(), &InputLayout);
    safeRelease(VSCode);
    if (FAILED(hr))
    {
        std::cerr << "Create input layout failed: " << hresultToString(hr) << "\n";
        return false;
    }

    ID3DBlob* particleVSCode = nullptr;
    if (!compileShaderFromFile(shaderPath(L"ParticleVertex.vs"), "vs_5_0", &particleVSCode)) 
        return false;

    hr = device->CreateVertexShader(particleVSCode->GetBufferPointer(), particleVSCode->GetBufferSize(), nullptr, &particleVertexShader);
    if (FAILED(hr))
    {
        safeRelease(particleVSCode);
        std::cerr << "CreateVertexShader ParticleVertex failed: " << hresultToString(hr) << "\n";
        return false;
    }

    hr = device->CreateInputLayout(particleInputDesc, 5, particleVSCode->GetBufferPointer(), particleVSCode->GetBufferSize(), &particleInputLayout);
    safeRelease(particleVSCode);
    if (FAILED(hr))
    {
        std::cerr << "Create particle input layout failed: " << hresultToString(hr) << "\n";
        return false;
    }

    ID3DBlob* pixelCode = nullptr;
    if (!compileShaderFromFile(shaderPath(L"ColorPixel.ps"), "ps_5_0", &pixelCode)) 
        return false;

    hr = device->CreatePixelShader(pixelCode->GetBufferPointer(), pixelCode->GetBufferSize(), nullptr, &pixelShader);
    safeRelease(pixelCode);
    if (FAILED(hr))
    {
        std::cerr << "CreatePixelShader ColorPixel failed: " << hresultToString(hr) << "\n";
        return false;
    }

    return true;
}

bool Renderer::initParticleBaseBuffer()
{
    std::vector<Vertex> vertices;
    vertices.reserve(ParticleBaseVertexCount);

    auto pointOnUnitSphere = [](float phi, float theta) -> float3
    {
        float cosPhi = std::cos(phi);
        return float3{
            cosPhi * std::cos(theta),
            std::sin(phi),
            cosPhi * std::sin(theta)
        };
    };

    auto addParticleTriangle = [&](float3 a, float3 b, float3 c)
    {
        vertices.push_back(makeVertexN(a, a, 1.0f, 1.0f, 1.0f));
        vertices.push_back(makeVertexN(b, b, 1.0f, 1.0f, 1.0f));
        vertices.push_back(makeVertexN(c, c, 1.0f, 1.0f, 1.0f));
    };

    for (int stack = 0; stack < ParticleSphereStacks; ++stack)
    {
        float phi0 = -XM_PIDIV2 + XM_PI * static_cast<float>(stack) / static_cast<float>(ParticleSphereStacks);
        float phi1 = -XM_PIDIV2 + XM_PI * static_cast<float>(stack + 1) / static_cast<float>(ParticleSphereStacks);

        for (int slice = 0; slice < ParticleSphereSlices; ++slice)
        {
            float theta0 = XM_2PI * static_cast<float>(slice) / static_cast<float>(ParticleSphereSlices);
            float theta1 = XM_2PI * static_cast<float>(slice + 1) / static_cast<float>(ParticleSphereSlices);

            float3 a = pointOnUnitSphere(phi0, theta0);
            float3 b = pointOnUnitSphere(phi0, theta1);
            float3 c = pointOnUnitSphere(phi1, theta1);
            float3 d = pointOnUnitSphere(phi1, theta0);

            addParticleTriangle(a, b, c);
            addParticleTriangle(a, c, d);
        }
    }

    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = static_cast<UINT>(vertices.size() * sizeof(Vertex));
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;

    D3D11_SUBRESOURCE_DATA data{};
    data.pSysMem = vertices.data();

    HRESULT hr = device->CreateBuffer(&desc, &data, &particleBaseVertexBuffer);
    if (FAILED(hr))
    {
        std::cerr << "Create particle base vertex buffer failed: " << hresultToString(hr) << "\n";
        return false;
    }

    return true;
}

void Renderer::resize(HWND hwnd)
{
    if (!swapChain || !context || !hwnd)
        return;

    RECT rc{};
    GetClientRect(hwnd, &rc);
    width = std::max<LONG>(1, rc.right - rc.left);
    height = std::max<LONG>(1, rc.bottom - rc.top);

    context->OMSetRenderTargets(0, nullptr, nullptr);
    releaseRenderTargets();

    HRESULT hr = swapChain->ResizeBuffers(2, static_cast<UINT>(width), static_cast<UINT>(height), DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    if (FAILED(hr))
    {
        MessageBoxW(hwnd, L"ResizeBuffers failed", L"DirectX error", MB_OK | MB_ICONERROR);
        return;
    }

    if (!initRenderTargets())
        MessageBoxW(hwnd, L"Back buffer reconfiguration failed", L"DirectX error", MB_OK | MB_ICONERROR);
}

bool Renderer::initStates()
{
    D3D11_RASTERIZER_DESC rasterDesc{};
    rasterDesc.FillMode = D3D11_FILL_SOLID;
    rasterDesc.CullMode = D3D11_CULL_NONE;
    rasterDesc.DepthClipEnable = TRUE;

    HRESULT hr = device->CreateRasterizerState(&rasterDesc, &rasterizerState);
    if (FAILED(hr))
    {
        std::cerr << "CreateRasterizerState failed: " << hresultToString(hr) << "\n";
        return false;
    }

    D3D11_DEPTH_STENCIL_DESC depthDesc{};
    depthDesc.DepthEnable = TRUE;
    depthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    depthDesc.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;

    hr = device->CreateDepthStencilState(&depthDesc, &depthState);
    if (FAILED(hr))
    {
        std::cerr << "CreateDepthStencilState failed: " << hresultToString(hr) << "\n";
        return false;
    }

    D3D11_BLEND_DESC blendDesc{};
    blendDesc.RenderTarget[0].BlendEnable = TRUE;
    blendDesc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    blendDesc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    blendDesc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    blendDesc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    blendDesc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    blendDesc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;

    hr = device->CreateBlendState(&blendDesc, &blendState);
    if (FAILED(hr))
    {
        std::cerr << "CreateBlendState failed: " << hresultToString(hr) << "\n";
        return false;
    }

    return true;
}

bool Renderer::initConstantBuffer()
{
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(SceneConstantBuffer);
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;

    HRESULT hr = device->CreateBuffer(&desc, nullptr, &constantBuffer);
    if (FAILED(hr))
    {
        std::cerr << "Create constant buffer failed: " << hresultToString(hr) << "\n";
        return false;
    }
    return true;
}

bool Renderer::isKeyDown(int key) const
{
    if (!hwnd) 
        return false;

    return (GetAsyncKeyState(key) & 0x8000) != 0;
}

void Renderer::setTitle(const std::string& title)
{
    if (hwnd)
        SetWindowTextA(hwnd, title.c_str());
}

void Renderer::render( 
    SceneObjects& scene,
    const Emitter& emitter,
    const std::vector<ParticleSnapshot>& particles,
    float particleRadius,
    float timeLeft,
    int score,
    int targetScore,
    const std::string& selectedName)
{
    if (!device || !context)
        return;

    if (width <= 0 || height <= 0)
        return;

    D3D11_VIEWPORT viewport{};
    viewport.TopLeftX = 0.0f;
    viewport.TopLeftY = 0.0f;
    viewport.Width = static_cast<float>(width);
    viewport.Height = static_cast<float>(height);
    viewport.MinDepth = 0.0f;
    viewport.MaxDepth = 1.0f;

    float clearColor[4] = {0x2B / 255.0f, 0x30 / 255.0f, 0x34 / 255.0f, 1.0f};
    context->OMSetRenderTargets(1, &renderTargetView, depthStencilView);
    context->RSSetViewports(1, &viewport);
    context->ClearRenderTargetView(renderTargetView, clearColor);
    context->ClearDepthStencilView(depthStencilView, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);

    XMFLOAT3 cameraPos(0.0f, 4.0f, -32.0f);
    XMFLOAT3 targetPos(0.0f, -3.0f, 0.0f);
    XMMATRIX view = BuildViewMatrix(cameraPos, targetPos);
    XMMATRIX proj = BuildProjectionMatrix(static_cast<float>(width) / static_cast<float>(height), 0.1f, 100.0f);

    SceneConstantBuffer cb{};
    cb.mvp = view * proj;
    cb.pointSize = std::max(0.055f, particleRadius * 1.70f);

    XMFLOAT3 lightPos(cameraPos.x, cameraPos.y + 5.0f, cameraPos.z - 2.0f);
    float3 light = normalize(float3{lightPos.x - targetPos.x, lightPos.y - targetPos.y, lightPos.z - targetPos.z});
    cb.lightDir = XMFLOAT3(light.x, light.y, light.z);

    context->UpdateSubresource(constantBuffer, 0, nullptr, &cb, 0, 0);
    context->VSSetConstantBuffers(0, 1, &constantBuffer);
    context->PSSetConstantBuffers(0, 1, &constantBuffer);

    context->IASetInputLayout(InputLayout);
    context->RSSetState(rasterizerState);
    context->OMSetDepthStencilState(depthState, 0);
    float blendFactor[4] = {0, 0, 0, 0};
    context->OMSetBlendState(blendState, blendFactor, 0xffffffff);

    drawSceneObjects(scene, emitter, score, targetScore);
    drawParticles(particles);
    renderImGui(scene, timeLeft, score, targetScore, selectedName);

    HRESULT hr = swapChain->Present(1, 0);
    if (FAILED(hr))
        std::cerr << "SwapChain Present failed: " << hresultToString(hr) << "\n";
}

bool Renderer::ensureDynamicVertexBuffer(ID3D11Buffer** buffer, size_t& capacity, size_t requiredBytes, size_t growUnitBytes)
{
    if (requiredBytes == 0)
        return true;

    if (*buffer && capacity >= requiredBytes)
        return true;

    safeRelease(*buffer);
    capacity = std::max(requiredBytes, capacity * 2 + growUnitBytes);

    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = static_cast<UINT>(capacity);
    desc.Usage = D3D11_USAGE_DYNAMIC;
    desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    HRESULT hr = device->CreateBuffer(&desc, nullptr, buffer);
    if (FAILED(hr))
    {
        std::cerr << "Create dynamic vertex buffer failed: " << hresultToString(hr) << "\n";
        return false;
    }
    return true;
}

bool Renderer::uploadDynamicVertexBuffer(ID3D11Buffer* buffer, const void* data, size_t bytes)
{
    if (bytes == 0)
        return true;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    HRESULT hr = context->Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped);
    if (FAILED(hr))
    {
        std::cerr << "Map vertex buffer failed: " << hresultToString(hr) << "\n";
        return false;
    }

    std::memcpy(mapped.pData, data, bytes);
    context->Unmap(buffer, 0);
    return true;
}

void Renderer::drawParticles(const std::vector<ParticleSnapshot>& particles)
{
    if (particles.empty() || !particleBaseVertexBuffer)
        return;

    std::vector<ParticleInstance> instances;
    instances.reserve(particles.size());

    for (const auto& particle : particles)
    {
        instances.push_back(ParticleInstance{
            particle.position.x,
            particle.position.y,
            particle.position.z,
            particle.type
        });
    }

    size_t bytes = instances.size() * sizeof(ParticleInstance);

    if (!ensureDynamicVertexBuffer(&particleInstanceBuffer, particleInstanceCapacity, bytes, sizeof(ParticleInstance) * 1024)) 
        return;

    if (!uploadDynamicVertexBuffer(particleInstanceBuffer, instances.data(), bytes)) 
        return;

    ID3D11Buffer* buffers[] = { particleBaseVertexBuffer, particleInstanceBuffer };
    UINT strides[] = { sizeof(Vertex), sizeof(ParticleInstance) };
    UINT offsets[] = { 0, 0 };

    context->IASetInputLayout(particleInputLayout);
    context->IASetVertexBuffers(0, 2, buffers, strides, offsets);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetShader(particleVertexShader, nullptr, 0);
    context->PSSetShader(pixelShader, nullptr, 0);
    context->DrawInstanced(ParticleBaseVertexCount, static_cast<UINT>(instances.size()), 0, 0);

    context->IASetInputLayout(InputLayout);
}

void Renderer::drawSceneObjects(const SceneObjects& scene, const Emitter& emitter, int score, int targetScore)
{
    std::vector<Vertex> lines;
    std::vector<Vertex> mesh;
    lines.reserve(4096);
    mesh.reserve(4096);

    buildSceneGeometry(mesh, lines, scene, emitter, score, targetScore);

    if (!mesh.empty())
    {
        size_t bytes = mesh.size() * sizeof(Vertex);
        if (ensureDynamicVertexBuffer(&meshVertexBuffer, meshVertexCapacity, bytes, sizeof(Vertex) * 1024) &&
            uploadDynamicVertexBuffer(meshVertexBuffer, mesh.data(), bytes))
        {
            UINT stride = sizeof(Vertex);
            UINT offset = 0;
            context->IASetVertexBuffers(0, 1, &meshVertexBuffer, &stride, &offset);
            context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context->VSSetShader(sceneVertexShader, nullptr, 0);
            context->PSSetShader(pixelShader, nullptr, 0);
            context->Draw(static_cast<UINT>(mesh.size()), 0);
        }
    }

    if (lines.empty())
        return;

    size_t bytes = lines.size() * sizeof(Vertex);

    if (!ensureDynamicVertexBuffer(&lineVertexBuffer, lineVertexCapacity, bytes, sizeof(Vertex) * 1024)) 
        return;

    if (!uploadDynamicVertexBuffer(lineVertexBuffer, lines.data(), bytes)) 
        return;

    UINT stride = sizeof(Vertex);
    UINT offset = 0;
    context->IASetVertexBuffers(0, 1, &lineVertexBuffer, &stride, &offset);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    context->VSSetShader(sceneVertexShader, nullptr, 0);
    context->PSSetShader(pixelShader, nullptr, 0);
    context->Draw(static_cast<UINT>(lines.size()), 0);
}



void Renderer::releaseRenderTargets()
{
    safeRelease(renderTargetView);
    safeRelease(depthStencilView);
    safeRelease(depthStencilTexture);
}


bool Renderer::initImGui()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    return ImGui_ImplWin32_Init(hwnd) && ImGui_ImplDX11_Init(device, context);
}

void Renderer::shutdownImGui()
{
    if (ImGui::GetCurrentContext() != nullptr)
    {
        ImGui_ImplDX11_Shutdown();
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();
    }
}

void Renderer::renderImGui(SceneObjects& scene, float timeLeft, int score, int targetScore, const std::string& selectedName)
{
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();

    ImGui::Begin("Particle Game Controls");
    ImGui::Text("Time: %.1f s", timeLeft);
    ImGui::Text("Basket: %d / %d", score, targetScore);
    ImGui::Text("Selected by keyboard: %s", selectedName.c_str());
    ImGui::Separator();
    ImGui::TextUnformatted("Keyboard controls:");
    ImGui::BulletText("1 - sphere, 2 - block1, 3 - block2, 4 - plane");
    ImGui::BulletText("W/S - Z axis, A/D - X axis, Q/E - Y axis");
    ImGui::BulletText("R/F and T/G - rotate plane, P - pause, Esc - exit");
    ImGui::Separator();

    ImGui::End();

    ImGui::Begin("Move objects:");

    ImGui::Separator();

    auto drawPositionSliders = [](const char* id, float3& position)
    {
        ImGui::PushID(id);
        ImGui::SetNextItemWidth(200.0f);
        ImGui::SliderFloat("Left / Right", &position.x, -12.0f, 12.0f);
        ImGui::SetNextItemWidth(200.0f);
        ImGui::SliderFloat("Down / Up", &position.y, -16.0f, 12.0f);
        ImGui::SetNextItemWidth(200.0f);
        ImGui::SliderFloat("Back / Forward", &position.z, -12.0f, 12.0f);
        ImGui::PopID();
    };

    auto drawColorHint = [](const char* id, const char* text, float r, float g, float b)
    {
        ImGui::PushID(id);
        ImGui::ColorButton("##color", ImVec4(r, g, b, 1.0f), ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop, ImVec2(18.0f, 18.0f));
        ImGui::SameLine();
        ImGui::TextUnformatted(text);
        ImGui::PopID();
    };

    drawColorHint("sphere-color", "Sphere: pale turquoise #AFEEEE", SphereR, SphereG, SphereB);
    drawPositionSliders("sphere", scene.sphere.center);
    ImGui::Separator();

    drawColorHint("block1-color", "Block 1: blue #4682B4", Block1R, Block1G, Block1B);
    drawPositionSliders("block1", scene.block1.center);
    ImGui::Separator();

    drawColorHint("block2-color", "Block 2: salmon #FA8072", Block2R, Block2G, Block2B);
    drawPositionSliders("block2", scene.block2.center);
    ImGui::Separator();

    drawColorHint("plane-color", "Plane: yellow #FEE16C", PlaneR, PlaneG, PlaneB);
    drawPositionSliders("plane", scene.plane.point);
    if (ImGui::SliderFloat3("Plane normal", &scene.plane.normal.x, -1.0f, 1.0f))
        scene.plane.normal = normalize(scene.plane.normal);

    ImGui::End();

    ImGui::Render();
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
}

void Renderer::terminate()
{
    if (context)
    {
        context->OMSetRenderTargets(0, nullptr, nullptr);
        context->ClearState();
        context->Flush();
    }

    shutdownImGui();
    safeRelease(particleBaseVertexBuffer);
    safeRelease(particleInstanceBuffer);
    safeRelease(lineVertexBuffer);
    safeRelease(meshVertexBuffer);
    safeRelease(constantBuffer);
    safeRelease(blendState);
    safeRelease(depthState);
    safeRelease(rasterizerState);
    safeRelease(pixelShader);
    safeRelease(particleVertexShader);
    safeRelease(sceneVertexShader);
    safeRelease(particleInputLayout);
    safeRelease(InputLayout);
    releaseRenderTargets();
    safeRelease(swapChain);
    safeRelease(context);
    safeRelease(device);

    hwnd = nullptr;
}

