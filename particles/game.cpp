#include "game.h"

#include <algorithm>
#include <sstream>


namespace
{
    SimulationSettings initSettings()
    {
        SimulationSettings settings{};
        settings.particleCount = 20000;
        settings.targetScore = 1200;
        settings.gameDuration = 45.0f;
        settings.particleRadius = 0.105f;
        settings.respawnY = -18.0f;
        settings.damping = 1.0f;
        settings.surfaceFriction = 0.985f;
        settings.gravity = 9.8f;
        return settings;
    }

    Grid initGrid()
    {
        Grid grid{};
        grid.origin = float3{-16.0f, -20.0f, -16.0f};
        grid.cellSize = 1.0f;
        grid.dims = int3{32, 32, 32};
        return grid;
    }

    Emitter initEmitter()
    {
        Emitter emitter{};
        emitter.center = float3{-8.0f, 9.5f, 0.0f};
        emitter.size = float3{4.8f, 0.35f, 4.8f};
        emitter.spawnVelocity = float3{0.0f, -1.0f, 0.0f};
        return emitter;
    }

    SceneObjects initScene()
    {
        SceneObjects scene{};

        scene.sphere.center = float3{8.0f, -8.0f, 0.0f};
        scene.sphere.radius = 3.0f;

        scene.block1.center = float3{2.5f, 4.5f, 0.0f};
        scene.block1.halfSize = float3{4.2f, 3.55f, 1.15f};

        scene.block2.center = float3{-8.0f, 0.5f, 1.2f};
        scene.block2.halfSize = float3{3.0f, 0.55f, 1.05f};

        scene.plane.point = float3{-2.0f, -0.1f, -2.5f};
        scene.plane.normal = normalize(float3{0.9f, 0.0f, -0.15f});

        scene.basket.minPoint = float3{1.5f, -16.0f, -2.8f};
        scene.basket.maxPoint = float3{9.5f, -13.5f, 2.8f};

        return scene;
    }
} 

Game::Game() 
    : settings(initSettings()), grid(initGrid()), emitter(initEmitter()), scene(initScene()), 
    particles(settings.particleCount, grid) {}

Game::~Game()
{
    shutdown();
}

bool Game::initialize(HWND hwnd, int width, int height)
{
    if (!renderer.initialize(hwnd, width, height))
        return false;

    std::string openclError;
    if (!particles.initialize(1337UL, &openclError))
    {
        std::string message = "OpenCL initialization failed:\n\n" + openclError;
        MessageBoxA(hwnd, message.c_str(), "particles", MB_OK | MB_ICONERROR);
        return false;
    }

    startTime = std::chrono::high_resolution_clock::now();
    lastFrameTime = startTime;
    initialized = true;
    return true;
}

void Game::frame()
{
    if (!initialized || !running)
        return;

    using clock = std::chrono::high_resolution_clock;
    auto now = clock::now();
    std::chrono::duration<float> frameDelta = now - lastFrameTime;
    lastFrameTime = now;

    constexpr float maxDt = 1.0f / 30.0f;
    float dt = std::min(frameDelta.count(), maxDt);
    float elapsed = std::chrono::duration<float>(now - startTime).count();

    processKbInput(dt);

    if (!paused)
        particles.simulateStep(dt, scene, settings, emitter);

    int score = particles.getScore();
    auto snapshot = particles.downloadActiveParticles();

    float timeLeft = std::max(0.0f, settings.gameDuration - elapsed);
    renderer.render(scene, emitter, snapshot, settings.particleRadius, timeLeft, score, settings.targetScore, selectedName());
    updateWindowTitle(elapsed, score);

    if (score >= settings.targetScore)
    {
        renderer.setTitle("Mission completed! Press Esc to exit.");
        paused = true;
    }

    if (elapsed >= settings.gameDuration)
    {
        renderer.setTitle("Mission failed. Press Esc to exit.");
        paused = true;
    }
}

void Game::resize(HWND hwnd)
{
    renderer.resize(hwnd);
}

void Game::shutdown()
{
    if (initialized)
    {
        renderer.terminate();
        initialized = false;
    }
}

void Game::processKbInput(float dt)
{
    if (renderer.isKeyDown(KEY_ESCAPE))
    {
        running = false;
        PostQuitMessage(0);
        return;
    }

    if (renderer.isKeyDown(KEY_1)) 
        selected = SelectedObject::Sphere;

    if (renderer.isKeyDown(KEY_2)) 
        selected = SelectedObject::Block1;

    if (renderer.isKeyDown(KEY_3)) 
        selected = SelectedObject::Block2;

    if (renderer.isKeyDown(KEY_4)) 
        selected = SelectedObject::Plane;

    bool pDown = renderer.isKeyDown(KEY_P);
    if (pDown && !previousPDown)
        paused = !paused;

    previousPDown = pDown;

    float moveSpeed = 6.0f;
    float tiltSpeed = 1.6f;

    float dx = 0.0f;
    float dy = 0.0f;
    float dz = 0.0f;

    if (renderer.isKeyDown(KEY_A)) 
        dx -= moveSpeed * dt;

    if (renderer.isKeyDown(KEY_D)) 
        dx += moveSpeed * dt;

    if (renderer.isKeyDown(KEY_Q)) 
        dy += moveSpeed * dt;

    if (renderer.isKeyDown(KEY_E)) 
        dy -= moveSpeed * dt;

    if (renderer.isKeyDown(KEY_W)) 
        dz -= moveSpeed * dt;

    if (renderer.isKeyDown(KEY_S)) 
        dz += moveSpeed * dt;

    if (dx != 0.0f || dy != 0.0f || dz != 0.0f)
        move(dx, dy, dz);

    if (renderer.isKeyDown(KEY_R)) 
        rotate(tiltSpeed * dt, 0.0f);

    if (renderer.isKeyDown(KEY_F)) 
        rotate(-tiltSpeed * dt, 0.0f);

    if (renderer.isKeyDown(KEY_T)) 
        rotate(0.0f, tiltSpeed * dt);

    if (renderer.isKeyDown(KEY_G)) 
        rotate(0.0f, -tiltSpeed * dt);
}

void Game::move(float dx, float dy, float dz)
{
    switch (selected)
    {
    case SelectedObject::Sphere:
        scene.sphere.center.x += dx;
        scene.sphere.center.y += dy;
        scene.sphere.center.z += dz;
        break;
    case SelectedObject::Block1:
        scene.block1.center.x += dx;
        scene.block1.center.y += dy;
        scene.block1.center.z += dz;
        break;
    case SelectedObject::Block2:
        scene.block2.center.x += dx;
        scene.block2.center.y += dy;
        scene.block2.center.z += dz;
        break;
    case SelectedObject::Plane:
        scene.plane.point.x += dx;
        scene.plane.point.y += dy;
        scene.plane.point.z += dz;
        break;
    }
}

void Game::rotate(float nxDelta, float nzDelta)
{
    if (selected != SelectedObject::Plane)
        return;

    scene.plane.normal.x += nxDelta;
    scene.plane.normal.z += nzDelta;
    scene.plane.normal.y = std::max(0.25f, scene.plane.normal.y);
    scene.plane.normal = normalize(scene.plane.normal);
}

void Game::updateWindowTitle(float elapsedSeconds, int score)
{
    float timeLeft = std::max(0.0f, settings.gameDuration - elapsedSeconds);
    std::ostringstream oss;
    oss << "Particles | Time: " << static_cast<int>(timeLeft + 0.5f)
    << "s | Score: " << score << "/" << settings.targetScore
    << " | Selected: " << selectedName()
    << " | " << (paused ? "paused" : "running");
    renderer.setTitle(oss.str());
}

std::string Game::selectedName() const
{
    switch (selected)
    {
        case SelectedObject::Sphere: 
            return "sphere";
        case SelectedObject::Block1: 
            return "block1";
        case SelectedObject::Block2: 
            return "block2";
        case SelectedObject::Plane: 
            return "plane";
    }
    return "unknown";
}
