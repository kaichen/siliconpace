#include "ane/marginal.hpp"
#include "test.hpp"

using namespace flash;

int main() {
    // Rounding the crossing to the nearest integer would overfill the GPU.
    MarginalInput in{10,10,25,42,0,0,10};
    auto plan=marginal_plan(in);
    CHECK(plan.count==1 && plan.gain_ms==10);
    CHECK(plan.ane_left_ms==90 && plan.gpu_left_ms==67);
    in.decode_left_ms=40;
    CHECK(marginal_plan(in).count==1); // Equal finish times favor less Metal.
    in.decode_left_ms=39.999;
    CHECK(marginal_plan(in).count==2);
    in.metal_ms=70;
    CHECK(marginal_plan(in).count==0);

    // Shared-resource interference applies once per additional GPU segment.
    in={10,10,10,20,0,4,10};
    plan=marginal_plan(in);
    CHECK(plan.count==5 && plan.gain_ms==30);
    CHECK(plan.ane_left_ms==70 && plan.gpu_left_ms==70);
    in.interference_ms=12;
    CHECK(marginal_plan(in).count==0);

    // The half-finished ANE segment cannot move. Its decoder tail affects
    // the decision but is excluded from the reported encoder horizon.
    plan=marginal_plan({1.5,10,8,16,12,0,1});
    CHECK(plan.count==1 && plan.gain_ms==3);
    CHECK(plan.ane_left_ms==5 && plan.gpu_left_ms==24);
    CHECK(marginal_plan({1.5,10,8,16,0,0,1}).count==0);
    CHECK(marginal_plan({2.5,10,1,1,30,0,2}).count==2);
    CHECK(marginal_plan({1e9,10,30,2e9,0,0,1000000000}).count==200000000);
}
