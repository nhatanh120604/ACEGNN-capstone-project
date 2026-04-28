import torch
import torch.nn as nn
from models.ace_message_passing import (
    ACELayer,
    extract_k_hop_edges,
    extract_structural_roles,
)
from models.basic_block import Classification_Module


class ACEGNN(nn.Module):
    """
    Adaptive Contextual Echo (ACE) Graph Neural Network wrapper.
    """

    def __init__(
        self,
        node_dim,
        edge_dim,
        hidden_dim,
        layers,
        num_classes_tasks,
        filt_sizes,
        regression=False,
        max_hop=3,
        use_echo=True,
        use_role=True,
        learnable_decay=True,
    ):
        super(ACEGNN, self).__init__()

        self.regression = regression
        self.num_tasks = num_classes_tasks
        self.max_hop = max_hop
        self.use_echo = use_echo
        self.use_role = use_role

        # Initial projection mapping input atom features to a fixed hidden dimension
        self.proj_node = nn.Linear(node_dim, hidden_dim)

        # Build ACE blocks
        # "layers" is typically a list of number of blocks per segment
        # "filt_sizes" is a list of channel depths per segment
        self.blocks = nn.ModuleList()
        inplanes = hidden_dim

        for idx, (filt_size, num_blocks) in enumerate(zip(filt_sizes, layers)):
            for b in range(num_blocks):
                self.blocks.append(
                    ACELayer(
                        in_channels=inplanes,
                        out_channels=filt_size,
                        edge_dim=edge_dim,
                        max_hop=max_hop,
                        use_echo=use_echo,
                        use_role=use_role,
                        learnable_decay=learnable_decay,
                    )
                )
                inplanes = filt_size

        # The final output dimension is the last filter size specified
        final_dim = filt_sizes[-1]

        # Create a task-specific classification head for each requested task
        for t_id in range(self.num_tasks):
            setattr(
                self,
                "task%d_fc1_c0" % (t_id + 1),
                Classification_Module(
                    num_features_xd=final_dim, output_dim=1, regression=self.regression
                ),
            )

    def forward(self, data, return_latent=False):
        """
        Forward Pass.
        Returns a list of outputs for compatibility.
        """
        x, edge_index, edge_attr, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )
        num_nodes = x.size(0)

        # Pre-compute exact chemical hop topologies for the entire graph batch ONCE
        cached_roles = None
        if self.use_role:
            cached_roles = extract_structural_roles(edge_index, num_nodes)

        hop_edges_dict = None
        if self.use_echo and self.max_hop > 1:
            hop_edges_dict = extract_k_hop_edges(edge_index, num_nodes, self.max_hop)

        x = self.proj_node(x)

        # Sequentially pass through ACE Layers
        for block in self.blocks:
            x = block(
                x,
                edge_index,
                edge_attr,
                batch,
                hop_edges_dict=hop_edges_dict,
                cached_roles=cached_roles,
            )

        # The output must be a list of length `self.num_tasks`
        # for downstream training code loops
        outputs = []
        latents = []

        for t_id in range(self.num_tasks):
            if return_latent:
                output, x_pool, x_latent = getattr(self, "task%d_fc1_c0" % (t_id + 1))(
                    x, batch, return_latent=True
                )
                outputs.append(output)
                latents.append((x_pool, x_latent))
            else:
                output = getattr(self, "task%d_fc1_c0" % (t_id + 1))(x, batch)
                outputs.append(output)

        if return_latent:
            return outputs, latents

        return outputs
