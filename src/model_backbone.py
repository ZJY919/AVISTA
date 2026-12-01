import math
from typing import Dict, List, Optional, Tuple

import pytorch_lightning as pl
import rtdl
import torch
import torch.nn.functional as F
import torchvision.models as models
from torch import nn, optim
from torchmetrics import Accuracy, MeanSquaredError, functional

from .protocol import materialize_selected_token, resolve_max_steps


class Identity(nn.Module):
    def forward(self, x):
        return x


class ValueFreeScorer(nn.Module):
    """Paper-style value-free acquisition scorer using image features and attribute prototypes only."""

    def __init__(
        self,
        image_dim: int,
        token_dim: int,
        table_dim: int,
        attn_dim: int,
        disable_prototype_matching: bool = False,
        disable_calibration_head: bool = False,
    ):
        super().__init__()
        hidden_dim = max(attn_dim * 2, 128)
        self.table_dim = table_dim
        self.attn_dim = attn_dim
        self.disable_prototype_matching = disable_prototype_matching
        self.disable_calibration_head = disable_calibration_head
        if self.disable_prototype_matching and self.disable_calibration_head:
            raise ValueError("prototype matching and calibration head cannot both be disabled")
        self.query_proj = nn.Linear(image_dim, attn_dim)
        self.key_proj = nn.Linear(token_dim, attn_dim)
        self.baseline = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, table_dim),
        )

    def forward(self, image_state: torch.Tensor, prototypes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        query = self.query_proj(image_state)
        keys = self.key_proj(prototypes)
        scores = torch.matmul(query, keys.transpose(0, 1)) / math.sqrt(self.attn_dim)
        calibration = self.baseline(image_state)
        if self.disable_prototype_matching:
            # State-only D-dimensional action head. The attribute identities are
            # represented by output coordinates rather than prototype matching.
            centered_scores = calibration
        elif self.disable_calibration_head:
            centered_scores = scores / math.sqrt(self.table_dim)
        else:
            centered_scores = (scores - calibration) / math.sqrt(self.table_dim)
        acquisition_indicator = F.relu(centered_scores)
        return centered_scores, acquisition_indicator


class FTT(pl.LightningModule):
    def __init__(self, n_num_features, cat_cardinalities, num_classes, args):
        super().__init__()
        self.num_con = n_num_features
        self.num_cat = len(cat_cardinalities)
        self.cat_cardinalities = cat_cardinalities
        self.num_classes = num_classes
        self.lr = args.ftt_lr
        self.d_token = args.d_token

        self.tab_model = rtdl.FTTransformer.make_baseline(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            d_token=self.d_token,
            attention_dropout=0.1,
            n_blocks=3,
            ffn_d_hidden=int(self.d_token * 0.75),
            ffn_dropout=0.2,
            residual_dropout=0.0,
            d_out=self.num_classes,
        )
        self.loss_fn = F.cross_entropy if num_classes > 1 else MeanSquaredError()
        if self.num_classes > 1:
            self.accuracy = Accuracy(task="multiclass", num_classes=self.num_classes)

    def _prepare_inputs(self, num_features, cat_features):
        if self.num_con == 0:
            num_features = None
        if self.num_cat == 0:
            cat_features = None
        return num_features, cat_features

    def _format_outputs(self, outputs, labels):
        if self.num_classes == 1:
            return outputs.reshape(-1), labels.reshape(-1)
        return outputs, labels.reshape(-1)

    def tokenize(self, num_features, cat_features):
        num_features, cat_features = self._prepare_inputs(num_features, cat_features)
        return self.tab_model.feature_tokenizer(num_features, cat_features)

    def encode_tokens(self, tokens):
        x = self.tab_model.cls_token(tokens)
        transformer = self.tab_model.transformer
        for layer_idx, layer in enumerate(transformer.blocks):
            query_idx = (
                transformer.last_layer_query_idx
                if layer_idx + 1 == len(transformer.blocks)
                else None
            )
            x_residual = transformer._start_residual(layer, "attention", x)
            x_residual, _ = layer["attention"](
                x_residual if query_idx is None else x_residual[:, query_idx],
                x_residual,
                *transformer._get_kv_compressions(layer),
            )
            if query_idx is not None:
                x = x[:, query_idx]
            x = transformer._end_residual(layer, "attention", x, x_residual)

            x_residual = transformer._start_residual(layer, "ffn", x)
            x_residual = layer["ffn"](x_residual)
            x = transformer._end_residual(layer, "ffn", x, x_residual)
            x = layer["output"](x)

        token_embeddings = x[:, :-1]
        outputs = transformer.head(x)
        return token_embeddings, outputs

    def forward(self, num_features, cat_features):
        tokens = self.tokenize(num_features, cat_features)
        return self.encode_tokens(tokens)

    def get_feature_embedding(self):
        con_embedding = None
        cat_embedding = None

        for name, param in self.tab_model.named_parameters():
            if name == "feature_tokenizer.cat_tokenizer.embeddings.weight":
                token_means = []
                split_embeddings = torch.split(param, self.cat_cardinalities, dim=0)
                for tensor in split_embeddings:
                    token_means.append(torch.mean(tensor, dim=0, keepdim=True))
                cat_embedding = torch.cat(token_means, dim=0)
            if name == "feature_tokenizer.num_tokenizer.weight":
                con_embedding = param

        if con_embedding is not None and cat_embedding is not None:
            return torch.cat((con_embedding, cat_embedding), dim=0)
        if con_embedding is not None:
            return con_embedding
        return cat_embedding

    def training_step(self, batch, batch_idx):
        (num_features, cat_features, _), labels = batch
        _, outputs = self(num_features, cat_features)
        outputs, labels = self._format_outputs(outputs, labels)
        loss = self.loss_fn(outputs, labels)
        if self.num_classes > 1:
            acc = self.accuracy(outputs, labels)
            self.log("train_acc", acc)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        (num_features, cat_features, _), labels = batch
        _, outputs = self(num_features, cat_features)
        outputs, labels = self._format_outputs(outputs, labels)
        loss = self.loss_fn(outputs, labels)
        if self.num_classes > 1:
            acc = self.accuracy(outputs, labels)
            self.log("val_acc", acc)
        self.log("val_loss", loss)
        return loss

    def test_step(self, batch, batch_idx):
        (num_features, cat_features, _), labels = batch
        _, outputs = self(num_features, cat_features)
        outputs, labels = self._format_outputs(outputs, labels)
        loss = self.loss_fn(outputs, labels)
        self.test_outputs.append(outputs.detach().cpu())
        self.test_labels.append(labels.detach().cpu())
        self.test_losses.append(loss.detach().cpu())
        return {"loss": loss.detach()}

    def on_test_epoch_start(self):
        self.test_outputs = []
        self.test_labels = []
        self.test_losses = []

    def on_test_epoch_end(self):
        preds = torch.cat(self.test_outputs, dim=0)
        targets = torch.cat(self.test_labels, dim=0)
        mean_loss = torch.stack(self.test_losses).mean()
        if self.num_classes > 1:
            test_acc = functional.accuracy(preds, targets, task="multiclass", num_classes=self.num_classes)
            self.log("test_acc", test_acc, on_epoch=True, on_step=False)
            self.log("test_loss", mean_loss, on_epoch=True, on_step=False)
        else:
            test_mae = torch.mean(torch.abs(preds - targets))
            test_mse = torch.mean((preds - targets) ** 2)
            self.log("Test_MAE", test_mae, on_epoch=True, on_step=False)
            self.log("Test_MSE", test_mse, on_epoch=True, on_step=False)
            self.log("Test_RMSE", torch.sqrt(test_mse), on_epoch=True, on_step=False)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.tab_model.parameters(), lr=self.lr)


class ImageClassifier(nn.Module):
    def __init__(
        self,
        device,
        in_dims: int = 2048,
        model_name: str = "resnet",
        num_classes: int = 2,
        n_num_features: int = 0,
        cat_cardinalities: Optional[List[int]] = None,
        ftt=None,
        args=None,
    ):
        super().__init__()
        cat_cardinalities = cat_cardinalities or []
        self.args = args
        self.out_dim = num_classes
        self.model_name = model_name
        self.d_token = args.d_token
        self.num_selection = args.num_selection
        self.table_dim = n_num_features + len(cat_cardinalities)
        self.con_fc_num = n_num_features
        self.cat_fc_num = len(cat_cardinalities)
        self.cat_cardinalities = cat_cardinalities
        self.gumbel_tau = args.gumbel_tau
        self.runtime_device = torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")

        backbone, in_dims, img_fc = self._build_backbone(model_name, in_dims)
        self.backbone = backbone
        self.img_fc = img_fc
        self.in_dims = in_dims

        if ftt is None:
            self.tab_model = FTT(n_num_features, cat_cardinalities, num_classes, args).to(self.runtime_device)
            self.freeze_ftt = False
        else:
            self.tab_model = ftt.to(self.runtime_device)
            self.freeze_ftt = True
            for _, param in self.tab_model.named_parameters():
                param.requires_grad = False

        attn_dim = getattr(args, "selector_attn_dim", 128)
        self.selector = ValueFreeScorer(
            self.in_dims,
            self.d_token,
            self.table_dim,
            attn_dim,
            disable_prototype_matching=bool(getattr(args, "disable_prototype_matching", False)),
            disable_calibration_head=bool(getattr(args, "disable_calibration_head", False)),
        ).to(self.runtime_device)
        self.tab_to_img = nn.Sequential(
            nn.Linear(self.d_token, 512),
            nn.ReLU(),
            nn.Linear(512, self.in_dims),
        )
        self.img_to_tab = nn.Linear(self.in_dims, self.d_token)
        self.concat_fc = nn.Linear(self.in_dims + self.d_token, self.out_dim)
        self.merge_proj = nn.Sequential(
            nn.Linear(self.in_dims, 512),
            nn.ReLU(),
            nn.Linear(512, self.out_dim),
        )

    def _build_backbone(self, model_name: str, in_dims: int):
        if model_name == "resnet":
            backbone = models.resnet50(weights=models.resnet.ResNet50_Weights.IMAGENET1K_V1)
            in_dims = backbone.fc.in_features
            img_fc = nn.Sequential(nn.Linear(in_dims, 1024), nn.Linear(1024, self.out_dim))
            backbone.fc = Identity()
        elif model_name == "densenet":
            backbone = models.densenet121(weights=models.densenet.DenseNet121_Weights.IMAGENET1K_V1)
            in_dims = backbone.classifier.in_features
            img_fc = nn.Sequential(nn.Linear(in_dims, 1024), nn.Linear(1024, self.out_dim))
            backbone.classifier = Identity()
        elif model_name == "inception":
            backbone = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)
            in_dims = backbone.fc.in_features
            img_fc = nn.Sequential(nn.Linear(in_dims, 1024), nn.Linear(1024, self.out_dim))
            backbone.fc = Identity()
        elif model_name == "mobilenet":
            backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            in_dims = backbone.classifier[-1].in_features
            img_fc = nn.Sequential(nn.Linear(in_dims, 1024), nn.Linear(1024, self.out_dim))
            backbone.classifier[-1] = Identity()
        else:
            raise ValueError(f"Unsupported backbone: {model_name}")
        return backbone, in_dims, img_fc

    def _max_steps(self) -> int:
        configured_steps = int(getattr(self.args, "num_feature", 0))
        return resolve_max_steps(self.num_selection, configured_steps, self.table_dim)

    def _prepare_selection_logits(self, centered_scores, acquisition_indicator, hard_mask):
        available = hard_mask <= 0
        masked_scores = centered_scores.masked_fill(~available, float("-inf"))
        masked_indicator = acquisition_indicator.masked_fill(~available, float("-inf"))
        selection_logits = masked_indicator.masked_fill(masked_indicator <= 0, float("-inf"))
        active_rows = ~torch.isinf(selection_logits).all(dim=1)

        if (~active_rows).any():
            fallback_rows = ~active_rows
            fallback_logits = masked_scores[fallback_rows]
            selection_logits[fallback_rows] = fallback_logits
            active_rows = ~torch.isinf(selection_logits).all(dim=1)

        return selection_logits, active_rows

    def _sample_selection(self, logits, active_rows, selection_mode):
        selections = torch.zeros_like(logits)
        if not active_rows.any():
            return selections

        active_logits = logits[active_rows]
        if selection_mode == "st_gumbel":
            sampled = F.gumbel_softmax(active_logits, tau=self.gumbel_tau, hard=True, dim=-1)
        elif selection_mode == "soft":
            sampled = F.softmax(active_logits / max(self.gumbel_tau, 1e-6), dim=-1)
        else:
            index = torch.argmax(active_logits, dim=-1)
            sampled = F.one_hot(index, num_classes=logits.size(-1)).to(active_logits.dtype)
        selections[active_rows] = sampled
        return selections

    def _materialize_selected_token(self, selection, raw_tokens, prototypes):
        """Forward uses the queried value token; selector gradients use value-free prototypes.

        With straight-through Gumbel-Softmax, using ``selection * raw_tokens`` directly
        would let the selector's surrogate gradient depend on every candidate value
        token in the batch. The additive zero-forward proxy below preserves the hard
        queried-value forward pass while routing selector gradients through attribute
        prototypes, which are independent of instance-specific values.
        """
        return materialize_selected_token(selection, raw_tokens, prototypes)

    def _fuse_step(self, current_state, selected_token):
        projected_token = self.tab_to_img(selected_token)
        return current_state + projected_token

    def _merge_prediction(self, final_state, acquired_token_sum):
        fused_image = final_state
        if self.args.merge_type == "concat":
            merged_features = torch.cat((final_state, acquired_token_sum), dim=1)
            fused_logits = self.concat_fc(merged_features)
        elif self.args.merge_type == "add":
            merged_features = fused_image
            fused_logits = self.merge_proj(fused_image)
        else:
            raise ValueError(f"Unsupported merge type: {self.args.merge_type}")
        return merged_features, fused_logits, fused_image

    def sequential_fusion(self, img, tab_con, tab_cat, selection_mode="argmax"):
        image_features = self.backbone(img)
        raw_tokens = self.tab_model.tokenize(tab_con, tab_cat)
        contextual_tokens, tab_out = self.tab_model.encode_tokens(raw_tokens)
        prototypes = self.tab_model.get_feature_embedding().to(img.device)

        batch_size = image_features.size(0)
        hard_mask = torch.zeros((batch_size, self.table_dim), device=img.device)
        acquired_token_sum = torch.zeros((batch_size, self.d_token), device=img.device)

        selection_history: List[torch.Tensor] = []
        selected_token_history: List[torch.Tensor] = []
        image_state_history: List[torch.Tensor] = []
        indicator_history: List[torch.Tensor] = []

        current_state = image_features
        for _ in range(self._max_steps()):
            centered_scores, acquisition_indicator = self.selector(current_state, prototypes)
            selection_logits, active_rows = self._prepare_selection_logits(
                centered_scores=centered_scores,
                acquisition_indicator=acquisition_indicator,
                hard_mask=hard_mask,
            )
            if not active_rows.any():
                break

            selection = self._sample_selection(selection_logits, active_rows, selection_mode)
            selected_token = self._materialize_selected_token(selection, raw_tokens, prototypes)

            image_state_history.append(current_state)
            indicator_history.append(acquisition_indicator)
            selection_history.append(selection)
            selected_token_history.append(selected_token)

            acquired_token_sum = acquired_token_sum + selected_token
            current_state = self._fuse_step(current_state, selected_token)
            hard_mask = torch.clamp(hard_mask + selection.detach(), max=1.0)

        merged_features, fused_logits, fused_image = self._merge_prediction(current_state, acquired_token_sum)

        if selection_history:
            selections = torch.stack(selection_history, dim=0)
            selected_tokens = torch.stack(selected_token_history, dim=0)
            image_states = torch.stack(image_state_history, dim=0)
            indicators = torch.stack(indicator_history, dim=0)
        else:
            selections = image_features.new_zeros((0, batch_size, self.table_dim))
            selected_tokens = image_features.new_zeros((0, batch_size, self.d_token))
            image_states = image_features.new_zeros((0, batch_size, self.in_dims))
            indicators = image_features.new_zeros((0, batch_size, self.table_dim))

        return {
            "img_logits": self.img_fc(image_features),
            "tab_logits": tab_out,
            "fused_logits": fused_logits,
            "merged_features": merged_features,
            "fused_image": fused_image,
            "image_features": image_features,
            "raw_tokens": raw_tokens,
            "contextual_tokens": contextual_tokens,
            "prototypes": prototypes,
            "selection_mask": hard_mask,
            "selection_history": selections,
            "selected_token_history": selected_tokens,
            "image_state_history": image_states,
            "indicator_history": indicators,
        }

    def forward(self, img, tab_con, tab_cat, selection_mode="argmax"):
        return self.sequential_fusion(img, tab_con, tab_cat, selection_mode=selection_mode)


class ImageModelWithRTDL(pl.LightningModule):
    def __init__(
        self,
        n_num_features,
        cat_cardinalities,
        num_classes,
        ftt,
        args,
        vaild_loader,
        model_name="resnet",
    ):
        super().__init__()
        self.args = args
        self.learning_rate = args.learning_rate
        self.num_classes = num_classes
        self.model_name = model_name
        self.ftt = ftt
        self.net_img_clf = ImageClassifier(
            args.device,
            model_name=model_name,
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            num_classes=num_classes,
            ftt=self.ftt,
            args=args,
        )
        if self.num_classes > 1:
            self.measure_fn = Accuracy(task="multiclass", num_classes=self.num_classes)
            self.loss_fn = F.cross_entropy
        else:
            self.measure_fn = F.mse_loss
            self.loss_fn = F.mse_loss
        self.valid_loader = vaild_loader
        self.test_count = 0

    def _format_outputs(self, outputs, labels):
        if self.num_classes == 1:
            return outputs.reshape(-1), labels.reshape(-1)
        return outputs, labels.reshape(-1)

    def _compute_divergence_loss(self, image_state_history, selected_token_history, selection_history):
        if image_state_history.size(0) == 0:
            return image_state_history.new_zeros(())

        projected_image = self.net_img_clf.img_to_tab(
            image_state_history.reshape(-1, image_state_history.size(-1))
        )
        selected_tokens = selected_token_history.reshape(-1, selected_token_history.size(-1))
        valid_mask = selection_history.sum(dim=-1).reshape(-1) > 0
        if not valid_mask.any():
            return projected_image.new_zeros(())

        cosine = F.cosine_similarity(projected_image[valid_mask], selected_tokens[valid_mask], dim=-1)
        return F.relu(cosine).mean()

    def _shared_step(self, batch, stage: str, selection_mode: str):
        (table_features_con, table_features_cat, image_features), label = batch
        outputs = self.net_img_clf(
            image_features,
            table_features_con,
            table_features_cat,
            selection_mode=selection_mode,
        )

        fused_logits, label = self._format_outputs(outputs["fused_logits"], label)
        img_logits, _ = self._format_outputs(outputs["img_logits"], label)
        tab_logits, _ = self._format_outputs(outputs["tab_logits"], label)

        fused_loss = self.loss_fn(fused_logits, label)
        img_loss = self.loss_fn(img_logits, label)
        tab_loss = self.loss_fn(tab_logits, label)
        div_loss = self._compute_divergence_loss(
            outputs["image_state_history"],
            outputs["selected_token_history"],
            outputs["selection_history"],
        )
        total_loss = fused_loss + self.args.div_lambda * div_loss

        avg_selected = outputs["selection_mask"].sum(dim=1).mean()
        self.log(f"{stage}_img_loss", img_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_tab_loss", tab_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_fused_loss", fused_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_div_loss", div_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_selected_attr", avg_selected, on_step=(stage == "train"), on_epoch=True)
        if stage == "train":
            self.log("loss", total_loss)
        elif stage == "val" and self.num_classes > 1:
            val_acc = self.measure_fn(fused_logits, label)
            self.log("val_acc", val_acc, on_step=False, on_epoch=True)
        self.log(f"{stage}_loss", total_loss, on_step=(stage == "train"), on_epoch=True)
        return total_loss, fused_logits, label

    def training_step(self, batch, batch_idx):
        total_loss, _, _ = self._shared_step(batch, stage="train", selection_mode="st_gumbel")
        return total_loss

    def validation_step(self, batch, batch_idx):
        total_loss, _, _ = self._shared_step(batch, stage="val", selection_mode="argmax")
        return total_loss

    def test_step(self, batch, batch_idx):
        _, preds, targets = self._shared_step(batch, stage="test", selection_mode="argmax")
        loss = self.loss_fn(preds, targets)
        self.test_count += 1
        self.test_outputs.append(preds.detach().cpu())
        self.test_labels.append(targets.detach().cpu())
        self.test_losses.append(loss.detach().cpu())
        return {"loss": loss.detach()}

    def on_test_epoch_start(self):
        self.test_outputs = []
        self.test_labels = []
        self.test_losses = []

    def on_test_epoch_end(self):
        preds = torch.cat(self.test_outputs, dim=0)
        targets = torch.cat(self.test_labels, dim=0)
        mean_loss = torch.stack(self.test_losses).mean()
        if self.num_classes > 1:
            test_acc = functional.accuracy(preds, targets, task="multiclass", num_classes=self.num_classes)
            test_precision = functional.precision(
                preds, targets, task="multiclass", num_classes=self.num_classes, average="micro"
            )
            test_recall = functional.recall(
                preds, targets, task="multiclass", num_classes=self.num_classes, average="micro"
            )
            test_auroc = functional.auroc(preds, targets, task="multiclass", num_classes=self.num_classes)
            test_f1 = functional.f1_score(
                preds, targets, task="multiclass", num_classes=self.num_classes, average="micro"
            )
            self.log("Test_Acc", test_acc, on_epoch=True, on_step=False)
            self.log("Test_Precision", test_precision, on_epoch=True, on_step=False)
            self.log("Test_Recall", test_recall, on_epoch=True, on_step=False)
            self.log("Test_AUROC", test_auroc, on_epoch=True, on_step=False)
            self.log("Test_F1", test_f1, on_epoch=True, on_step=False)
            self.log("Test_Loss", mean_loss, on_epoch=True, on_step=False)
        else:
            test_mae = torch.mean(torch.abs(preds - targets))
            test_mse = torch.mean((preds - targets) ** 2)
            self.log("Test_MAE", test_mae, on_epoch=True, on_step=False)
            self.log("Test_MSE", test_mse, on_epoch=True, on_step=False)
            self.log("Test_RMSE", torch.sqrt(test_mse), on_epoch=True, on_step=False)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.net_img_clf.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-6)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "name": "cosine_annealing",
                "scheduler": scheduler,
            },
        }
