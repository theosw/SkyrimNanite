// Depth textures span both eyes. Software depth buffers use view-local indices.
int3 EyeDepthTexel(int2 pixel, int2 viewOrigin)
{
    return int3(pixel + viewOrigin, 0);
}
