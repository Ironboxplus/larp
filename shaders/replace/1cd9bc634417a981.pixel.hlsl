// Hand-written HLSL replacement for 1cd9bc634417a981 (clustered deferred main
// lighting pixel shader, standard PBR variant without sheen/fuzz).

#include "view_heap_layout.hlsli"
#define LARP_SHEEN_FUZZ 0
#include "deferred_lighting_common.hlsli"
