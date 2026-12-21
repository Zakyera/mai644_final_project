#pragma once
#include <array>
#include <cstdint>
#include <vector>
namespace learned {
using Row = std::array<double,6>; // raw source, raw destination, patch L1, native landmark ID
bool enabled();
void scores(int64_t previous, int64_t current, const std::vector<Row>& rows);
void keyframe(int64_t id,int64_t stamp);
float lookup(int64_t keyframe_id,int64_t landmark);
void record_use(int64_t keyframe_id,int64_t landmark,float w);
}
