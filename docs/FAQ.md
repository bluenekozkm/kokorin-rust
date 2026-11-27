# Can I use it with ComfyUI?
Not at the moment, kokorin has no way to run through comfy ui yet. But I already have plans for it, so stay tuned.

# I see the GPU barely doing anything?
This is due to kokorin's ring-safety mechanism. Turn it off in the settings. This mechanism exists because "I" would crash my desktop without it, so it can't be removed. Also, some parts of the pipeline are not yet optimized, so you'll still see stretches where the GPU is barely doing anything — I'll try to fix that.

# I see high memory usage when editing many images?
Honestly, I haven't found a solution for this yet; if you know one, please open a PR.

# Which quantization should I use?
Q8 is the best, but if your machine is too constrained, you can use Q4.
