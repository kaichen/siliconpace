#include "siliconpace/pace.h"
#include <unistd.h>

int main(void) {
    sp_pace_meter* meter=sp_pace_create();
    if (!meter) return 1;
    sp_pace_sample s={0};
    usleep(120000);
    int ok=sp_pace_read(meter,.05,&s) && s.interval_s>=.1 &&
           s.own_gpu_fraction>0 && s.own_gpu_fraction<=.5 &&
           s.thermal_state>=0 && s.thermal_state<=3;
    sp_pace_destroy(meter);
    return !ok;
}
