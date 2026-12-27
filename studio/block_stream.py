"""Static GPU prefix and a two-slot CUDA ring for the remaining Qwen BF16 blocks."""

import torch
import psutil


class BlockStream:
    def __init__(self, model, device):
        self.copy = torch.cuda.Stream(device=device)
        self.device = device
        self.handles = []
        blocks = model.transformer_blocks
        for key, child in model.named_children():
            if child is not blocks:
                child.to(device)
        size = sum(p.numel() * p.element_size() for p in blocks[0].parameters())
        free = torch.cuda.mem_get_info()[0]
        self.resident = min(24, int((free - 5 * 2**30) / size) - 2)
        if (
            self.resident < 1
            or psutil.virtual_memory().available < (len(blocks) - self.resident) * size + 7 * 2**30
        ):
            raise RuntimeError('Vapauta muistia BF16-ajoa varten.')
        for b in blocks[: self.resident]:
            b.to(device)
        self.host = []
        self.params = []
        # The pinned allocator rounds each allocation to a power of two. Pack
        # three ~655 MiB layers at a time into a single 2 GiB allocation.
        self.data = []
        numel = size // 2
        if not 0 < numel * 6 <= 2**31:
            raise ValueError('Odottamaton lohkokoko')
        for i, b in enumerate(blocks[self.resident :]):
            if i % 3 == 0:
                slab = torch.empty(
                    numel * min(3, len(blocks) - self.resident - i),
                    dtype=torch.bfloat16,
                    pin_memory=True,
                )
            data = slab.narrow(0, (i % 3) * numel, numel)
            offset = 0
            params = list(b.parameters())
            for p in params:
                if p.device.type != 'cpu' or p.dtype != torch.bfloat16:
                    raise ValueError('Odottamaton lohkon laite tai tietotyyppi')
                view = data.narrow(0, offset, p.numel()).view_as(p)
                view.copy_(p.data)
                p.data = view
                offset += p.numel()
            assert offset == data.numel()
            self.data.append(data)
            self.params.append(params)
            self.host.append([p.data for p in params])
            self.handles.append(b.register_forward_pre_hook(self.before(i)))
            self.handles.append(b.register_forward_hook(self.after(i)))
        self.slots = [torch.empty_like(self.data[0], device=device) for _ in range(2)]
        sizes = [p.numel() for p in self.host[0]]
        self.views = [
            [t.view_as(p) for t, p in zip(slot.split(sizes), self.host[0], strict=True)]
            for slot in self.slots
        ]
        self.done = [torch.cuda.Event() for _ in self.slots]
        self.ready = [torch.cuda.Event() for _ in self.slots]
        self.copy.wait_stream(torch.cuda.current_stream())
        self.handles.append(
            blocks[0].register_forward_pre_hook(lambda module, args: self.prefetch(0))
        )

    def prefetch(self, i):
        slot = i % 2
        with torch.cuda.stream(self.copy):
            self.copy.wait_event(self.done[slot])
            self.slots[slot].copy_(self.data[i], non_blocking=True)
            self.ready[slot].record()

    def before(self, i):
        def setup(module, args):
            torch.cuda.current_stream().wait_event(self.ready[i % 2])
            for param, t in zip(self.params[i], self.views[i % 2], strict=True):
                param.data = t
            if i + 1 < len(self.params):
                self.prefetch(i + 1)

        return setup

    def after(self, i):
        def restore(module, args, result):
            self.done[i % 2].record()
            for param, t in zip(self.params[i], self.host[i], strict=True):
                param.data = t

        return restore

    def close(self):
        torch.cuda.synchronize()
        for hook in self.handles:
            hook.remove()
