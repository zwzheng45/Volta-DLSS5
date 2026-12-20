// VoltaDLSS5.fx - the place of the DLSS 5 pass among the ReShade effects (Volta DLSS 5 add-on).
//
// This technique draws nothing. With "DLSS 5 runs: Custom" chosen on the add-on's "Volta DLSS 5" tab, the add-on
// runs DLSS 5 right after this technique: switch it on and drag it to the place in ReShade's list of effects
// where DLSS 5 should act. Effects above it are part of the picture DLSS 5 works on, effects below it are
// applied to the result.
//
// Goes into ReShade's Shaders folder (reshade-shaders\Shaders). Needs nothing else: no ReShade.fxh.

texture VoltaDLSS5Nothing { Width = 1; Height = 1; Format = R8; };

// All three corners in one point: a triangle without a pixel in it.
void VoltaDLSS5NothingVS(in uint id : SV_VertexID, out float4 position : SV_Position)
{
    position = float4(0.0, 0.0, 0.0, 1.0);
}

float4 VoltaDLSS5NothingPS(float4 position : SV_Position) : SV_Target
{
    return 0.0;
}

technique VoltaDLSS5 <
    ui_tooltip = "The place of the DLSS 5 pass (Volta DLSS 5 add-on, \"DLSS 5 runs: Custom\").\n"
                 "Effects above this entry are part of the picture DLSS 5 works on,\n"
                 "effects below it are applied to the result. Draws nothing itself.";
>
{
    pass
    {
        VertexShader = VoltaDLSS5NothingVS;
        PixelShader = VoltaDLSS5NothingPS;
        RenderTarget = VoltaDLSS5Nothing;
    }
}
