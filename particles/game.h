#pragma once

#include <chrono>
#include <string>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "geometry.h"
#include "particles.h"
#include "renderer.h"


class Game
{
public:
    Game();
    ~Game();

    bool initialize(HWND hwnd, int width, int height);
    void frame();
    void resize(HWND hwnd);
    void shutdown();
    bool isRunning() const { return running; }

private:
    enum class SelectedObject
    {
        Sphere,
        Block1,
        Block2,
        Plane
    };

    SimulationSettings settings{};
    Grid grid{};
    Emitter emitter{};
    SceneObjects scene{};
    ParticleSimulator particles;
    Renderer renderer;

    SelectedObject selected = SelectedObject::Sphere;
    bool running = true;
    bool paused = false;
    bool previousPDown = false;
    bool initialized = false;

    std::chrono::high_resolution_clock::time_point startTime{};
    std::chrono::high_resolution_clock::time_point lastFrameTime{};

    void processKbInput(float dt);
    void move(float dx, float dy, float dz);
    void rotate(float nxDelta, float nzDelta);
    void updateWindowTitle(float elapsedSeconds, int score);
    std::string selectedName() const;
};
