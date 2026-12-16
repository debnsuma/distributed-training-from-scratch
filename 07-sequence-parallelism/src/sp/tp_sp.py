"""Tensor parallelism with sequence parallelism.

Inside the split layers nothing changes. Between them, each rank now holds
only its own share of the tokens, so layer norm, dropout and the residual
additions work on 1/N of the activation.
"""
import torch
import torch.distributed as dist
import torch.nn as nn
from layers import GatherTokens, ScatterTokens, all_reduce, my_slice, sliced_parameters
from vanilla_tp import TensorParallelBlock


class SequenceParallelBlock(TensorParallelBlock):
    """The same block with two collectives swapped.

    Entering the split layers is now an all-gather: my tokens become all tokens.
    Leaving them is a reduce-scatter: the partial sums are added up and each
    rank keeps the result for its own tokens only. The forward pass is
    inherited unchanged. Only the shapes flowing through it differ:

        x                  (batch, tokens / N, hidden)    my tokens, full width
        after `enter`      (batch, tokens, hidden)        all tokens, for the split layers
        after `leave`      (batch, tokens / N, hidden)    my tokens again
    """

    enter, leave = GatherTokens, ScatterTokens


def my_tokens(x):
    """This rank's share of a (batch, tokens, ...) tensor."""
    return x[:, my_slice(x.shape[1])]


def split(model):
    """Swap in the sequence-parallel blocks, and keep only this rank's tokens outside them."""
    model.blocks = nn.ModuleList(SequenceParallelBlock(block) for block in model.blocks)
    model.keep = my_tokens
    return model


def backward(model, loss):
    """Each rank holds the loss of its own tokens, which is 1/N of the batch.

    The weights that were cut up get their full gradient through the
    collectives. The parameters every rank keeps whole (layer norms, biases,
    embeddings, the head) only saw this rank's tokens, so their gradients are
    partial. One all-reduce adds the parts together.
    """
    (loss / dist.get_world_size()).backward()

    sliced = {id(p) for p in sliced_parameters(model)}
    whole = [p for p in model.parameters() if id(p) not in sliced and p.grad is not None]
    together = all_reduce(torch.cat([p.grad.flatten() for p in whole]), name="shared gradients")
    for p, grad in zip(whole, together.split([p.numel() for p in whole])):
        p.grad.copy_(grad.view_as(p))


def total(loss):
    """The batch's loss is the average of the ranks' losses."""
    summed = loss.detach().clone()
    dist.all_reduce(summed)
    return summed.item() / dist.get_world_size()


def dropout_seed(rank):
    """Each rank holds different tokens, so each rank draws its own dropout mask."""
    return 1 + rank
