/* vk_wait.h — a fence wait that tells a slow queue from a lost device.
 *
 * VK_TIMEOUT from vkWaitForFences says the work is not done yet; only the driver says the
 * device is lost (VK_ERROR_DEVICE_LOST, which amdgpu returns once the kernel has reset a GPU
 * that hung). The two waits that gave the device up at their limit (backend_vulkan.c's 10 s,
 * the uploads' and the synchronous steps'; vk_chain.c's 20 s, a frame's) took a queue held up
 * behind a frame that waits on its host part for a lost GPU: Inkling-2-Mini UD-Q4_K_XL at
 * 1048576 tokens on an RX 9060 XT, with a third of a step's experts on the CPU and some read
 * from disk, an upload queued behind such a frame timed out at 10 s, and the engine turned the
 * GPU off with 11 GB of RAM free and no reset in the kernel's log.
 *
 * So past its first limit the wait goes on in steps of that limit while the driver has not lost
 * the device, up to COLI_VK_FENCE_MAX_S (300 s), and says so. A first limit at or past that
 * (a software device's 5 minutes) is the whole wait, as before. */
#ifndef COLI_VK_WAIT_H
#define COLI_VK_WAIT_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

static inline VkResult coli_vk_fence_wait_patient(VkDevice dev, VkFence f, uint64_t step_ns, const char *what) {
    VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, step_ns);
    if (r != VK_TIMEOUT || !step_ns) return r;
    const char *e = getenv("COLI_VK_FENCE_MAX_S");
    const double max_s = e && atof(e) > 0 ? atof(e) : 300.0, step_s = (double)step_ns / 1e9;
    double waited = step_s;
    if (waited >= max_s) return r;
    fprintf(stderr, "[VK] %s: not done after %.0f s, and the driver has not lost the device: waiting on, up to %.0f s "
                    "(COLI_VK_FENCE_MAX_S)\n", what, waited, max_s);
    while (r == VK_TIMEOUT && waited < max_s) {
        r = vkGetFenceStatus(dev, f);   /* VK_ERROR_DEVICE_LOST once the driver has lost it */
        if (r == VK_NOT_READY) { r = vkWaitForFences(dev, 1, &f, VK_TRUE, step_ns); waited += step_s; }
    }
    if (r == VK_SUCCESS) fprintf(stderr, "[VK] %s: done after about %.0f s\n", what, waited);
    else if (r == VK_TIMEOUT) fprintf(stderr, "[VK] %s: still not done after %.0f s: the device counts as lost\n", what, waited);
    return r;
}

#endif
