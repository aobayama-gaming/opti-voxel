#pragma once

#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/variant/dictionary.hpp>

using namespace godot;

// The fluid's GPU pool check (FluidCheck, fluid_check.hpp) on a local RenderingDevice. run() is synchronous and needs a
// GPU (not --headless). Run: tools/fluid_test.sh
class FluidSpike : public Node {
    GDCLASS(FluidSpike, Node)

protected:
    static void _bind_methods();

public:
    // p_options: FluidCheck's ({ world }).
    Dictionary run(const Dictionary &p_options);
};
