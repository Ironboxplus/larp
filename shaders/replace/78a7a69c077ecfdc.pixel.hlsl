// Hand-written HLSL replacement for 78a7a69c077ecfdc (clustered deferred main
// lighting pixel shader, sheen/fuzz cloth and hair variant).

#include "view_heap_layout.hlsli"
#define LARP_SHEEN_FUZZ 1
#include "deferred_lighting_common.hlsli"
