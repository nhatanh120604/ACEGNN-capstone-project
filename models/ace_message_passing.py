import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree, softmax


def extract_k_hop_edges(edge_index, num_nodes, max_hop):
    """
    Computes exact k-hop topological distances using mathematically robust sparse matrices.
    Returns a dictionary mapping hop distance `k` to its `edge_index`.
    Scales flawlessly to massive graphs bypassing dense $O(N^3)$ memory explosions.
    """
    hop_edges = {}
    if edge_index.numel() == 0:
        return hop_edges

    device = edge_index.device
    val = torch.ones(edge_index.size(1), device=device)
    adj = torch.sparse_coo_tensor(edge_index, val, (num_nodes, num_nodes))

    A_k = adj.clone()
    visited_edges = edge_index.clone()

    for k in range(2, max_hop + 1):
        A_k = torch.sparse.mm(A_k, adj)
        A_k = A_k.coalesce()
        k_edges = A_k.indices()

        if k_edges.numel() == 0:
            break

        # 1-Dimensional edge vectorization for fast subset intersections
        hash_k = k_edges[0] * num_nodes + k_edges[1]
        hash_visit = visited_edges[0] * num_nodes + visited_edges[1]
        hash_self = torch.arange(num_nodes, device=device) * (num_nodes + 1)

        # Filter 1: Eliminate recursive self-loops
        mask_self = torch.isin(hash_k, hash_self, invert=True)
        hash_k = hash_k[mask_self]
        k_edges = k_edges[:, mask_self]

        # Filter 2: Eliminate previously mapped pathways
        mask_old = torch.isin(hash_k, hash_visit, invert=True)
        k_edges = k_edges[:, mask_old]

        hop_edges[k] = k_edges
        visited_edges = torch.cat([visited_edges, k_edges], dim=1)

    return hop_edges


def extract_structural_roles(edge_index, num_nodes):
    """
    Computes structural role proxy features dynamically:
    - Node Degree
    - Triangle completion approximations
    Strictly isolated to Sparse tensor geometry enabling macroscopic structural analysis.
    """
    if edge_index.numel() == 0:
        return torch.zeros((num_nodes, 2), dtype=torch.float, device=edge_index.device)

    deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float)

    # Triangle approximation mapping exactly to [A^3]_ii
    val = torch.ones(edge_index.size(1), device=edge_index.device, dtype=torch.float)
    adj = torch.sparse_coo_tensor(edge_index, val, (num_nodes, num_nodes))

    A2 = torch.sparse.mm(adj, adj)
    A3 = torch.sparse.mm(A2, adj).coalesce()

    # Triangles logically exist identically across the diagonal divided symmetrically
    diag_mask = A3.indices()[0] == A3.indices()[1]
    diag_vals = A3.values()[diag_mask]
    diag_idx = A3.indices()[0][diag_mask]

    triops = torch.zeros(num_nodes, device=edge_index.device)
    triops[diag_idx] = diag_vals / 2.0

    # Combine and arbitrarily normalize for deep network stability
    roles = torch.stack([deg / 10.0, triops / 5.0], dim=1)
    return roles


class ACEDirectLayer(MessagePassing):
    """
    Direct 1-hop message passing branch handling bonds.
    """

    def __init__(self, in_channels, out_channels, edge_dim, use_role=True):
        super(ACEDirectLayer, self).__init__(aggr="add", node_dim=0)
        self.use_role = use_role

        self.lin_node = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_channels, bias=False)

        # Attention over: node_i, node_j, edge_ij
        att_dim = 2 * out_channels + out_channels
        self.att = nn.Parameter(torch.Tensor(1, att_dim))

        # Decouple role guidance into a scalar bias to prevent diluting atom chemistry
        if self.use_role:
            self.role_bias_weight = nn.Parameter(torch.Tensor(1, 2 * out_channels))

        # LeakyReLU for attention
        self.leaky_relu = nn.LeakyReLU(0.2)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_node.weight)
        if self.lin_edge is not None:
            nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)
        if self.use_role:
            nn.init.xavier_uniform_(self.role_bias_weight)

    def forward(self, x, edge_index, edge_attr, r_proj=None):
        # x: [N, in_channels]
        # edge_attr: [E, edge_dim]
        # r_proj: [N, out_channels] projected roles

        x_proj = self.lin_node(x)
        e_proj = self.lin_edge(edge_attr)

        return self.propagate(edge_index, x=x_proj, edge_attr=e_proj, r_proj=r_proj)

    def message(self, x_i, x_j, edge_attr, r_proj_i, r_proj_j, index, ptr, size_i):
        # Focus primary attention purely on atom & bond features
        alpha = torch.cat([x_i, x_j, edge_attr], dim=-1)
        alpha = (alpha * self.att).sum(dim=-1)

        # Lightly bias the attention using structural roles
        if self.use_role:
            role_alpha = torch.cat([r_proj_i, r_proj_j], dim=-1)
            alpha = alpha + (role_alpha * self.role_bias_weight).sum(dim=-1)

        alpha = self.leaky_relu(alpha)

        # Normalize attention
        alpha = softmax(alpha, index, ptr, size_i)

        # Save attention weights for Visualization (Phase 1)
        self._alpha = alpha.detach().cpu()

        # FIX #1: Inject bond chemistry directly into the message payload!
        msg = F.leaky_relu(x_j + edge_attr)
        return msg * alpha.unsqueeze(-1)


class ACEEchoLayer(MessagePassing):
    """
    Multi-hop Echo branch applying distance decays.
    """

    def __init__(self, in_channels, out_channels, use_role=True):
        super(ACEEchoLayer, self).__init__(aggr="add", node_dim=0)
        self.use_role = use_role
        self.lin_node = nn.Linear(in_channels, out_channels, bias=False)

        att_dim = 2 * out_channels
        self.att = nn.Parameter(torch.Tensor(1, att_dim))

        if self.use_role:
            self.role_bias_weight = nn.Parameter(torch.Tensor(1, 2 * out_channels))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_node.weight)
        nn.init.xavier_uniform_(self.att)
        if self.use_role:
            nn.init.xavier_uniform_(self.role_bias_weight)

    def forward(self, x, edge_index, r_proj=None):
        x_proj = self.lin_node(x)
        return self.propagate(edge_index, x=x_proj, r_proj=r_proj)

    def message(self, x_i, x_j, r_proj_i, r_proj_j, index, ptr, size_i):
        alpha = torch.cat([x_i, x_j], dim=-1)
        alpha = (alpha * self.att).sum(dim=-1)

        if self.use_role:
            role_alpha = torch.cat([r_proj_i, r_proj_j], dim=-1)
            alpha = alpha + (role_alpha * self.role_bias_weight).sum(dim=-1)

        alpha = self.leaky_relu(alpha)
        alpha = softmax(alpha, index, ptr, size_i)

        # Save attention weights for Visualization (Phase 1)
        self._alpha = alpha.detach().cpu()

        msg = F.leaky_relu(x_j)
        return msg * alpha.unsqueeze(-1)


class ACELayer(nn.Module):
    """
    Complete Adaptive Contextual Echo Layer combining:
    - Structural Role Embeddings
    - Direct 1-hop Message Passing
    - Echo K-hop Message Passing
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        edge_dim,
        max_hop=3,
        use_echo=True,
        use_role=True,
        learnable_decay=True,
    ):
        super(ACELayer, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.max_hop = max_hop
        self.use_echo = use_echo
        self.use_role = use_role
        self.learnable_decay = learnable_decay

        # Structural roles
        if self.use_role:
            self.role_dim = 2  # degree, triangles
            self.lin_role = nn.Linear(self.role_dim, out_channels)

        # Direct Branch
        self.direct_mp = ACEDirectLayer(in_channels, out_channels, edge_dim, use_role)

        # Echo Branch
        if self.use_echo:
            self.echo_mp = ACEEchoLayer(in_channels, out_channels, use_role)
            if self.learnable_decay:
                self.hop_decay = nn.Parameter(torch.ones(max_hop + 1))
            else:
                self.register_buffer(
                    "hop_decay",
                    torch.tensor([1.0 / (k + 1) for k in range(max_hop + 1)]),
                )

        # Fusion and Transformation
        self.W_self = nn.Linear(in_channels, out_channels, bias=False)

        if in_channels != out_channels:
            self.shortcut_proj = nn.Linear(in_channels, out_channels, bias=False)
        else:
            self.shortcut_proj = nn.Identity()

        self.lambda_dir = nn.Parameter(torch.tensor([1.0]))
        self.lambda_echo = nn.Parameter(torch.tensor([0.1]))

        self.norm = nn.LayerNorm(out_channels)
        self.activation = nn.ReLU()

    def forward(
        self, x, edge_index, edge_attr, batch, hop_edges_dict=None, cached_roles=None
    ):
        num_nodes = x.size(0)

        # 1. Structural Roles Check
        r_proj = None
        if self.use_role:
            roles = (
                cached_roles
                if cached_roles is not None
                else extract_structural_roles(edge_index, num_nodes)
            )
            r_proj = F.leaky_relu(self.lin_role(roles))

        # 2. Direct Messages (1-hop)
        M_dir = self.direct_mp(x, edge_index, edge_attr, r_proj)

        # 3. Echo Messages (2-hop to K-hop)
        M_echo = torch.zeros_like(M_dir)
        if self.use_echo and self.max_hop > 1:
            if hop_edges_dict is None:
                hop_edges_dict = extract_k_hop_edges(
                    edge_index, num_nodes, self.max_hop
                )

            for k in range(2, self.max_hop + 1):
                if k in hop_edges_dict and hop_edges_dict[k].size(1) > 0:
                    k_edge_index = hop_edges_dict[k]
                    # Compute M^echo_k
                    M_echo_k = self.echo_mp(x, k_edge_index, r_proj)

                    # Apply hop decay
                    decay_k = (
                        torch.relu(self.hop_decay[k])
                        if self.learnable_decay
                        else self.hop_decay[k]
                    )
                    M_echo += decay_k * M_echo_k

        # 4. Fusion
        h_self = self.W_self(x)
        h_hat = h_self + self.lambda_dir * M_dir + self.lambda_echo * M_echo

        # 5. Residual + Norm + Act
        # Shortcut projected flawlessly across hidden dimensionality barriers
        out = self.norm(self.shortcut_proj(x) + self.activation(h_hat))

        return out
