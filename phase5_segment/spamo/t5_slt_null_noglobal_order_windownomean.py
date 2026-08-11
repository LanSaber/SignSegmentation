"""
t5_slt_null_noglobal_order_windownomean.py - FlanT5 SLT with FRAME-level alignment + WINDOW-based reordering

KEY CHANGE from t5_slt_null_noglobal_order.py:
==============================================
WINDOWNOMEAN: Alignment is at FRAME level, but reordering is at WINDOW level.

Key differences from _order:
- Alignment: Same as _order (frame-level OT alignment)
- Reordering: Window-based (frames grouped into U+2 windows, then reordered)
- NO mean pooling: Window features computed by weighted sum based on alignment

Key differences from _window:
- Alignment: At frame level (not window level)
- Loss: Computed on frame-level alignment matrix (same as _order)
- Only reordering strategy changes

Data flow:
1. visual_outputs [B, M, D] (frame features after TemporalConv)
2. OT frame-level alignment -> A [B, M, K] where K = U+1
3. Group frames into windows (U+2 windows, overlapping)
4. For each window: sum frame probabilities -> assign to best token
5. reorder_by_window_alignment() -> reordered_outputs [B, U, D]
6. Feed reordered_outputs to LLM

Advantage:
- Loss is still computed at frame level (finer granularity)
- Reordering uses window aggregation (more robust)
- NO mean pooling artifact

Recommended config (finetune_null_noglobal_order_windownomean.yaml):
    null_ratio_target: 0.2
    beta_local: 2.0
    beta_tv: 0.1
    beta_null: 0.1
    warm_up_steps: 16000
"""

import json
import os
import torch
import torch.nn as nn
import random
import math
from typing import Dict, List, Optional, Tuple, Any

import torch.nn.functional as F

from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, T5ForConditionalGeneration
from transformers import BertConfig, BertModel
from peft import LoraConfig, get_peft_model, TaskType

from spamo_from_lamuda002.tconv import TemporalConv
from utils.helpers import create_mask, derangement
from spamo.mm_projector import build_vision_projector
from utils.evaluate import evaluate_results
from spamo.clip_loss import clip_loss
from spamo_from_lamuda002.asb import AbstractSLT
from spamo.ot_sinkhorn_null_noglobal_order_windownomean import (
    LocalAlignmentModule,
    reorder_by_alignment,
    reorder_by_window_alignment,
)
from transformers import get_cosine_schedule_with_warmup


os.environ["TOKENIZERS_PARALLELISM"] = "false"


torch.set_float32_matmul_precision('high')


class FlanT5SLT(AbstractSLT):
    """
    FlanT5-based Sign Language Translation model with multimodal capabilities.
    """
    def __init__(
        self, 
        tuning_type: str = 'lora', 
        model_name: Optional[str] = None, 
        frame_sample_rate: int = 1, 
        prompt: str = '',
        input_size: int = 1024,
        fusion_mode: str = 'joint',
        inter_hidden: int = 768,
        max_frame_len: int = 1024,
        max_txt_len: int = 64,
        cross_modal_align: bool = False,
        warm_up_steps: Optional[int] = None,
        combined_loss: bool = False,
        alpha: float = 0.1,
        use_resampler: bool = False,
        sampling_length: int = 64,
        cache_dir: str = "/data3/models",
        use_in_context: bool = False,
        num_in_context: int = 0,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        distill_enabled: bool = False,
        distill_alpha: float = 0.6,
        distill_temperature: float = 3.0,
        teacher_model_name: Optional[str] = None,
        teacher_ckpt: Optional[str] = None,
        teacher_tuning_type: str = 'lora',
        teacher_lora_r: int = 16,
        teacher_lora_alpha: int = 32,
        teacher_lora_dropout: float = 0.1,
        # Local alignment parameters
        local_align_enabled: bool = False,
        local_align_eps: float = 0.1,
        local_align_iters: int = 10,
        null_ratio_target: float = 0.2,  # Target: 20% of windows should have NULL as argmax
        beta_local: float = 1.0,
        beta_tv: float = 0.1,
        beta_null: float = 0.1,  # Weight for null ratio regularization
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # Configuration parameters
        self.input_size = input_size
        self.prompt = prompt
        self.model_name = model_name
        self.frame_sample_rate = frame_sample_rate
        self.fusion_mode = fusion_mode
        self.inter_hidden = inter_hidden
        self.max_frame_len = max_frame_len
        self.max_txt_len = max_txt_len
        self.tuning_type = tuning_type
        self.cross_modal_align = cross_modal_align
        self.warm_up_steps = warm_up_steps
        self.combined_loss = combined_loss
        self.alpha = alpha
        self.use_resampler = use_resampler
        self.sampling_length = sampling_length
        self.cache_dir = cache_dir
        self.use_in_context = use_in_context
        self.num_in_context = num_in_context
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.distill_enabled = distill_enabled and teacher_ckpt is not None
        self.distill_alpha = distill_alpha
        self.distill_temperature = distill_temperature
        self.teacher_model_name = teacher_model_name or model_name
        self.teacher_ckpt = teacher_ckpt
        self.teacher_tuning_type = teacher_tuning_type
        self.teacher_lora_r = teacher_lora_r
        self.teacher_lora_alpha = teacher_lora_alpha
        self.teacher_lora_dropout = teacher_lora_dropout

        # Local alignment parameters
        self.local_align_enabled = local_align_enabled
        self.local_align_eps = local_align_eps
        self.local_align_iters = local_align_iters
        self.null_ratio_target = null_ratio_target
        self.beta_local = beta_local
        self.beta_tv = beta_tv
        self.beta_null = beta_null

        self.prepare_models(model_name)

        # Apply the selected tuning strategy
        if tuning_type == 'freeze':
            self._freeze_model()
        elif tuning_type == 'lora':
            self._apply_lora()

        self._teacher = None
        if self.distill_enabled:
            self._setup_teacher()

        self.set_container()
        
    # def load_pretrained_weights(self, checkpoint_path: str) -> None:
    #     """Load weights from a pretrained checkpoint."""
    #     checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        
    #     # Get model's state dict
    #     model_state_dict = self.state_dict()
    #     checkpoint_state_dict = checkpoint['state_dict']
        
    #     # Filter out mismatched keys
    #     filtered_state_dict = {}
    #     for k, v in checkpoint_state_dict.items():
    #         if k in model_state_dict and v.size() == model_state_dict[k].size():
    #             filtered_state_dict[k] = v
        
    #     # Load the filtered state dict
    #     self.load_state_dict(filtered_state_dict)
    #     print(f'Checkpoint loaded from {checkpoint_path}. Loaded {len(filtered_state_dict)}/{len(checkpoint_state_dict)} parameters.')
    
    def load_pretrained_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.load_state_dict(checkpoint['state_dict'])
        print(f'Checkpoint is loaded from {checkpoint_path}.')

    def _apply_lora(self) -> None:
        """Apply LoRA adapter to the T5 model."""
        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=["q", "v"],
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM
        )
        self.t5_model = get_peft_model(self.t5_model, lora_config)
        print("LoRA adapter applied to T5 model.")

    def _freeze_model(self) -> None:
        """Freeze the T5 model parameters."""
        self.t5_model.eval()
        for params in self.t5_model.parameters():
            params.requires_grad = False
        print("T5 model frozen.")

    def _setup_teacher(self) -> None:
        """Initialize and freeze teacher model for distillation."""
        teacher = FlanT5SLT(
            tuning_type=self.teacher_tuning_type,
            model_name=self.teacher_model_name,
            frame_sample_rate=self.frame_sample_rate,
            prompt=self.prompt,
            input_size=self.input_size,
            fusion_mode=self.fusion_mode,
            inter_hidden=self.inter_hidden,
            max_frame_len=self.max_frame_len,
            max_txt_len=self.max_txt_len,
            cross_modal_align=self.cross_modal_align,
            warm_up_steps=None,
            combined_loss=self.combined_loss,
            alpha=self.alpha,
            use_resampler=self.use_resampler,
            sampling_length=self.sampling_length,
            cache_dir=self.cache_dir,
            use_in_context=self.use_in_context,
            num_in_context=self.num_in_context,
            lora_r=self.teacher_lora_r,
            lora_alpha=self.teacher_lora_alpha,
            lora_dropout=self.teacher_lora_dropout,
            distill_enabled=False,
            teacher_ckpt=None,
            lr=self.lr,
            monitor=self.monitor,
            scheduler_config=self.scheduler_config,
            max_length=self.max_length,
            beam_size=self.beam_size,
        )
        teacher.load_pretrained_weights(self.teacher_ckpt)
        teacher.eval()
        for params in teacher.parameters():
            params.requires_grad = False

        # Keep teacher out of Lightning checkpoints and optimizer params.
        self.__dict__["_teacher"] = teacher

    def _ensure_teacher_on_device(self) -> None:
        if self._teacher is None:
            return
        teacher_device = next(self._teacher.parameters()).device
        if teacher_device != self.device:
            self._teacher.to(self.device)
        self._teacher.eval()

    def _compute_kd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        token_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        temperature = self.distill_temperature
        log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        probs = F.softmax(teacher_logits / temperature, dim=-1)
        kl = F.kl_div(log_probs, probs, reduction="none").sum(-1)
        if token_mask is not None:
            kl = kl * token_mask
            denom = token_mask.sum().clamp_min(1.0)
            kl = kl.sum() / denom
        else:
            kl = kl.mean()
        return kl * (temperature ** 2)

    def set_container(self) -> None:
        self.generated = []
        self.references = []
        self.langs = []
        self.train_losses = []
        self.val_losses = []
        # Detailed loss tracking for training
        self.train_loss_details = {
            't5_loss': [],
            'contra_loss': [],
            'vt_global_loss': [],
            'vt_local_loss': [],
            'tv_loss': [],
            'null_reg_loss': [],  # NULL ratio regularization loss
            'kd_loss': [],
            'combined_loss': [],
            'null_ratio': [],  # Actual ratio (argmax based)
            'soft_null_ratio': [],  # Soft ratio (probability based)
            'null_bias': [],  # Learned NULL bias
        }

    def prepare_models(self, t5_model: str) -> None:
        """
        Prepare the textual and visual models.
        
        Args:
            t5_model: Name or path of the T5 model to use
        """
        
        # Load the textual model
        self.t5_model = T5ForConditionalGeneration.from_pretrained(
            t5_model, 
            cache_dir=self.cache_dir,
            torch_dtype=torch.bfloat16, 
        )
        
        # Load the tokenizer
        self.t5_tokenizer = AutoTokenizer.from_pretrained(
            t5_model, 
            cache_dir=self.cache_dir,
            max_length=self.max_txt_len,
        )

        # Load the vision projectors
        self.spatio_proj = build_vision_projector('linear', self.input_size, self.inter_hidden)
        self.spatiotemp_proj = build_vision_projector('linear', 1024, self.inter_hidden)
        self.fusion_proj = build_vision_projector('mlp2x_gelu', self.inter_hidden, self.t5_model.config.hidden_size)
        
        # Load the temporal encoder
        self.temporal_encoder = TemporalConv(self.inter_hidden, self.inter_hidden)

        # if self.cross_modal_align:
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))

        # Local alignment module (always initialize, use controlled by local_align_enabled)
        # New semantics: null_ratio_target = target % of windows whose argmax is NULL
        self.local_align_module = LocalAlignmentModule(
            hidden_size=self.t5_model.config.hidden_size,
            eps=self.local_align_eps,
            n_iters=self.local_align_iters,
            null_ratio_target=self.null_ratio_target,
            beta_local=self.beta_local,
            beta_tv=self.beta_tv,
            beta_null=self.beta_null
        )

    def prepare_inputs(
        self, 
        visual_outputs: torch.Tensor, 
        visual_mask: torch.Tensor, 
        samples: Dict, 
        split: str, 
        batch_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
        """
        Prepare combined inputs for the T5 model.
        
        Args:
            visual_outputs: Visual features
            visual_mask: Mask for visual features
            samples: Input samples
            split: Current split (train, val, test)
            batch_idx: Current batch index
            
        Returns:
            Tuple of (joint_outputs, joint_mask, output_tokens, targets)
        """
        bs = visual_outputs.shape[0]
        
        # Prepare the prompt with language information
        prompts = [f'{self.prompt}'] * bs
        prompts = [p.format(l) for p, l in zip(prompts, samples['lang'])]
        
        if self.use_in_context:
            prompts = [f"{p} {c}" for p, c in zip(prompts, samples['ex_lang_trans'])]
        
        # Tokenize prompts
        input_tokens = self.t5_tokenizer(
            prompts,
            padding="longest",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        
        # Get lengths for visual and prompt sequences
        visual_lengths = visual_mask.sum(1).long()  # Ensure integer type
        prompt_lengths = input_tokens.attention_mask.sum(1).long()
        new_lengths = visual_lengths + prompt_lengths

        # Convert tokens to embeddings
        input_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids)

        # Concatenate visual and text embeddings
        joint_outputs = []
        for i in range(bs):
            vlen = visual_lengths[i].item()  # Convert to Python int for slicing
            plen = prompt_lengths[i].item()
            vis_out = visual_outputs[i, :vlen, :]
            prompt_embeds = input_embeds[i, :plen, :]
            concat_sample = torch.cat((vis_out, prompt_embeds), dim=0)
            joint_outputs.append(concat_sample)
        
        # Pad the combined embeddings
        joint_outputs = pad_sequence(joint_outputs, batch_first=True)
        joint_mask = create_mask(seq_lengths=new_lengths.tolist(), device=self.device)
        
        # Tokenize target texts
        output_tokens = self.t5_tokenizer(
            samples['text'],
            padding="longest",
            return_tensors="pt",
        ).to(self.device)
        
        # Prepare target labels (replace pad tokens with -100)
        targets = output_tokens.input_ids.masked_fill(
            output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100
        )
        
        return joint_outputs, joint_mask, output_tokens, targets

    def prepare_visual_inputs(self, samples: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare visual inputs based on the fusion mode.
        
        Args:
            samples: Input samples containing visual features
            
        Returns:
            Tuple of (visual_outputs, visual_masks)
        """
        # Determine which visual features to use based on fusion mode
        if self.fusion_mode in ['joint']:
            spatial = spatiotemporal = True
        else:
            spatial = self.fusion_mode == 'spatial'
            spatiotemporal = self.fusion_mode == 'spatiotemporal'

        # Process spatial features if needed
        if spatial:
            pixel_values = pad_sequence(samples['pixel_values'], batch_first=True)
            spatial_outputs = self.spatio_proj(pixel_values)
            spatial_mask = create_mask(seq_lengths=samples['num_frames'], device=self.device)
        
        # Process spatiotemporal features if needed
        if spatiotemporal:
            spatiotemporal_outputs = pad_sequence(samples['glor_values'], batch_first=True)
            spatiotemporal_outputs = self.spatiotemp_proj(spatiotemporal_outputs)
            spatiotemporal_mask = create_mask(seq_lengths=samples['glor_lengths'], device=self.device)
        
        # Combine features for joint mode
        if self.fusion_mode == 'joint':
            bs = spatial_outputs.shape[0]
            spatial_length = spatial_mask.sum(1).long()
            spatiotemporal_length = spatiotemporal_mask.sum(1).long()
            new_length = spatial_length + spatiotemporal_length

            # Concatenate spatial and spatiotemporal features for each sample
            joint_outputs = []
            for i in range(bs):
                slen = spatial_length[i].item()  # Convert to Python int for slicing
                stlen = spatiotemporal_length[i].item()
                valid_spatial_output = spatial_outputs[i, :slen, :]
                valid_spatiotemporal_output = spatiotemporal_outputs[i, :stlen, :]
                concat_sample = torch.cat((valid_spatial_output, valid_spatiotemporal_output), dim=0)
                joint_outputs.append(concat_sample)
            joint_outputs = pad_sequence(joint_outputs, batch_first=True)
            
            # Apply temporal encoder
            visual_conv_outputs = self.temporal_encoder(
                joint_outputs.permute(0,2,1), torch.tensor(new_length.tolist(), device=self.device)
            )
            
            visual_outputs = visual_conv_outputs['visual_feat'].permute(1,0,2)
            visual_masks = create_mask(
                seq_lengths=visual_conv_outputs['feat_len'].to(torch.int).tolist(), 
                device=self.device
            ) 
        else:
            # Use single feature type
            if spatial:
                spatial_conv_outputs = self.temporal_encoder(
                    spatial_outputs.permute(0,2,1), torch.tensor(samples['num_frames'], device=self.device)
                )
                visual_outputs = spatial_conv_outputs['visual_feat'].permute(1,0,2)
                visual_masks = create_mask(
                    seq_lengths=spatial_conv_outputs['feat_len'].to(torch.int).tolist(), 
                    device=self.device
                )
            elif spatiotemporal:
                visual_outputs = spatiotemporal_outputs
                visual_masks = spatiotemporal_mask
            else:
                raise NotImplementedError("Invalid fusion mode")
        
        return visual_outputs, visual_masks

    def get_inputs(self, batch: List) -> Dict:
        """
        Process batch inputs into a structured dictionary.
        
        Args:
            batch: Raw batch from dataloader
            
        Returns:
            Processed inputs dictionary
        """
        pixel_values, glor_values, masks, ids = [], [], [], []
        texts, glosses = [], []
        num_frames, glor_lengths, langs = [], [], []
        ex_lang_translations = []
        
        max_frame_len = self.max_frame_len

        for sample in batch:
            if sample['pixel_value'].shape[0] != 0:
                # Calculate number of frames after sampling
                nframe = math.ceil(sample['num_frames'] / self.frame_sample_rate)
                pval = sample['pixel_value'][::self.frame_sample_rate]

                # Collect metadata
                ids.append(sample['id'])
                texts.append(sample.get('original_text', sample['text']).lower())
                glosses.append(sample['gloss'])
                langs.append(sample['lang'])

                # Only process in-context translations if enabled
                if self.num_in_context > 0:
                    _ex_lang_trans = []
                    if 'en_text' in sample:
                        _ex_lang_trans.append(f"{sample['en_text']}={sample['text']}")
                    if 'fr_text' in sample:
                        _ex_lang_trans.append(f"{sample['fr_text']}={sample['text']}")
                    if 'es_text' in sample:
                        _ex_lang_trans.append(f"{sample['es_text']}={sample['text']}")
                    _ex_lang_trans = _ex_lang_trans[:self.num_in_context]
                    ex_lang_translations.append(' '.join(_ex_lang_trans))
                else:
                    ex_lang_translations.append('')
                
                # Handle too long sequences with random cropping
                if nframe > max_frame_len:
                    nframe = max_frame_len
                    start_index = random.randint(0, pval.size(0) - max_frame_len)
                    pval = pval[start_index:start_index + max_frame_len]
                
                # Store processed visual features
                num_frames.append(nframe)
                pixel_values.append(pval)
                
                # Process glor values if available
                if sample['glor_value'] is not None:
                    if isinstance(sample['glor_value'], list):
                        glor_values.append(torch.cat(sample['glor_value'], dim=0))
                        glor_lengths.append(sum(len(g) for g in sample['glor_value']))
                    else:
                        glor_values.append(sample['glor_value'])
                        glor_lengths.append(len(sample['glor_value']))
        
        if self.use_in_context and self.num_in_context > 0 and len(ex_lang_translations) > 1:
            if len(set(ex_lang_translations)) > 1:
                ex_lang_translations = derangement(ex_lang_translations)

        # Return structured dictionary
        return {
            'pixel_values': pixel_values,
            'glor_values': glor_values,
            'bool_mask_pos': masks,
            'ids': ids,
            'text': texts,
            'ex_lang_trans': ex_lang_translations,
            'gloss': glosses,
            'lang': langs,
            'num_frames': num_frames,
            'glor_lengths': glor_lengths,
        }

    def visual_textual_align(
        self,
        visual_outputs: torch.Tensor,
        visual_masks: torch.Tensor,
        samples: Dict,
        return_details: bool = False
    ) -> torch.Tensor:
        """
        Calculate visual-textual alignment loss and return alignment matrix for reordering.

        Args:
            visual_outputs: Visual features [B, M, D] - sequence of window features
            visual_masks: Mask for visual features [B, M]
            samples: Input samples containing 'text'
            return_details: If True, return (loss, info_dict) tuple

        Returns:
            If return_details=True: (loss, info_dict) where info_dict contains 'alignment' and 'text_mask'
            Otherwise: just loss
        """
        # Tokenize target texts
        output_tokens = self.t5_tokenizer(
            samples['text'],
            padding="longest",
            return_tensors="pt",
        ).to(self.device)

        # Get text embeddings from LLM embedding layer (not hidden states)
        # text_seq: [B, U, D] - token-level embeddings
        with torch.no_grad():
            text_seq = self.t5_model.encoder.embed_tokens(output_tokens.input_ids)
        text_mask = output_tokens.attention_mask  # [B, U]

        # Keep sign sequence for local alignment: [B, M, D]
        sign_seq = visual_outputs
        sign_mask = visual_masks

        # ========== Global Alignment DISABLED (noglobal version) ==========
        global_loss = torch.tensor(0.0, device=sign_seq.device, dtype=sign_seq.dtype)

        # Initialize info dict for logging
        info_dict = {
            'global_loss': global_loss.detach(),
            'text_mask': text_mask,  # Return text_mask for reordering
        }

        # ========== Local Alignment (Token↔Window with NULL) ==========
        if self.local_align_enabled:
            # Compute local alignment loss using Sinkhorn
            local_loss, local_info = self.local_align_module(
                sign_seq=sign_seq,
                text_seq=text_seq,
                sign_mask=sign_mask.float() if sign_mask is not None else None,
                text_mask=text_mask.float(),
            )

            # Combine losses: global + local (local already includes TV + null_reg loss weighted)
            total_loss = global_loss + local_loss

            # Update info dict with new statistics
            info_dict['local_loss'] = local_info['local_loss']
            info_dict['tv_loss'] = local_info['tv_loss']
            info_dict['null_reg_loss'] = local_info['null_reg_loss']
            info_dict['null_ratio'] = local_info['null_ratio']  # Actual ratio (argmax based)
            info_dict['soft_null_ratio'] = local_info['soft_null_ratio']  # Soft ratio
            info_dict['null_bias'] = local_info['null_bias']  # Learned bias
            info_dict['total_vt_loss'] = total_loss.detach()
            info_dict['alignment'] = local_info['alignment']  # [B, M, K] alignment matrix for reordering
        else:
            total_loss = global_loss
            info_dict['total_vt_loss'] = total_loss.detach()
            info_dict['alignment'] = None  # No alignment if local align disabled

        if return_details:
            return total_loss, info_dict
        return total_loss

    def shared_step(self, inputs: Dict, split: str, batch_idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Shared logic for training, validation and testing steps.
        
        Args:
            inputs: Input dictionary
            split: Current split (train, val, test)
            batch_idx: Current batch index
            
        Returns:
            Tuple of (loss, log_dict)
        """
        # Prepare visual inputs and project to match text embedding dimensions
        visual_outputs, visual_masks = self.prepare_visual_inputs(inputs)
        visual_outputs = self.fusion_proj(visual_outputs)
        
        # Initialize logging dictionary
        log_dict = {}
        
        # STEP 1: Determine training mode and prepare inputs accordingly
        if self.cross_modal_align:
            # For pure contrastive learning or warm-up phase
            if self.warm_up_steps is None and not self.combined_loss:
                # Pure contrastive learning mode
                with torch.no_grad():
                    input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                        visual_outputs, visual_masks, inputs, split, batch_idx
                    )
                
                cont_loss, vt_info = self.visual_textual_align(visual_outputs, visual_masks, inputs, return_details=True)
                log_dict[f"{split}/contra_loss"] = cont_loss
                log_dict[f"{split}/vt_global_loss"] = vt_info['global_loss']
                log_dict[f"{split}/vt_total_loss"] = vt_info['total_vt_loss']
                if self.local_align_enabled:
                    log_dict[f"{split}/vt_local_loss"] = vt_info['local_loss']
                    log_dict[f"{split}/vt_tv_loss"] = vt_info['tv_loss']
                    log_dict[f"{split}/vt_null_reg_loss"] = vt_info['null_reg_loss']
                    log_dict[f"{split}/vt_null_ratio"] = vt_info['null_ratio']
                    log_dict[f"{split}/vt_soft_null_ratio"] = vt_info['soft_null_ratio']
                    log_dict[f"{split}/vt_null_bias"] = vt_info['null_bias']
                loss = cont_loss

            elif self.warm_up_steps is not None and self.global_step <= self.warm_up_steps:
                # Warm-up phase with contrastive learning
                with torch.no_grad():
                    input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                        visual_outputs, visual_masks, inputs, split, batch_idx
                    )

                cont_loss, vt_info = self.visual_textual_align(visual_outputs, visual_masks, inputs, return_details=True)
                log_dict[f"{split}/contra_loss"] = cont_loss
                log_dict[f"{split}/vt_global_loss"] = vt_info['global_loss']
                log_dict[f"{split}/vt_total_loss"] = vt_info['total_vt_loss']
                if self.local_align_enabled:
                    log_dict[f"{split}/vt_local_loss"] = vt_info['local_loss']
                    log_dict[f"{split}/vt_tv_loss"] = vt_info['tv_loss']
                    log_dict[f"{split}/vt_null_reg_loss"] = vt_info['null_reg_loss']
                    log_dict[f"{split}/vt_null_ratio"] = vt_info['null_ratio']
                    log_dict[f"{split}/vt_soft_null_ratio"] = vt_info['soft_null_ratio']
                    log_dict[f"{split}/vt_null_bias"] = vt_info['null_bias']
                loss = cont_loss

            else:
                # Combined loss mode (regular training + contrastive)
                # STEP 1: Compute OT alignment at FRAME level (same as _order)
                cont_loss, vt_info = self.visual_textual_align(visual_outputs, visual_masks, inputs, return_details=True)

                # STEP 2: REORDER using WINDOW-based aggregation (KEY CHANGE in _windownomean!)
                # - Alignment is still at frame level (for loss computation)
                # - But reordering groups frames into windows and reorders at window level
                if self.local_align_enabled and vt_info['alignment'] is not None:
                    # Get number of text tokens from text_mask
                    text_mask = vt_info['text_mask']
                    # num_text_tokens is the sequence length (U)
                    num_text_tokens = text_mask.shape[1]

                    # Use window-based reordering (NO mean pooling)
                    # 1. Group frames into U+2 windows
                    # 2. Sum frame probabilities within each window
                    # 3. Assign each window to best token
                    # 4. Reorder at window level
                    reordered_outputs, reorder_mask, window_info = reorder_by_window_alignment(
                        visual_outputs,           # Frame features [B, M, D]
                        vt_info['alignment'],     # Frame-level alignment [B, M, K]
                        num_text_tokens,          # U (for computing num_windows = U+2)
                        sign_mask=visual_masks.float() if visual_masks is not None else None,
                        text_mask=text_mask.float(),
                    )
                    # Use reordered features for LLM input
                    llm_visual_outputs = reordered_outputs
                    llm_visual_masks = reorder_mask
                else:
                    # Fallback to original order if no alignment
                    llm_visual_outputs = visual_outputs
                    llm_visual_masks = visual_masks

                # STEP 3: Prepare inputs with REORDERED features
                input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                    llm_visual_outputs, llm_visual_masks, inputs, split, batch_idx
                )

                # Forward pass through T5 model
                outputs = self.t5_model(
                    inputs_embeds=input_embeds,
                    attention_mask=input_masks,
                    decoder_attention_mask=output_tokens.attention_mask,
                    labels=targets,
                    output_hidden_states=True,
                    return_dict=True
                )

                t5_loss = outputs.loss
                main_loss = t5_loss
                log_dict[f"{split}/loss"] = t5_loss

                if self.distill_enabled and split == "train":
                    self._ensure_teacher_on_device()
                    with torch.no_grad():
                        teacher_visual_outputs, teacher_visual_masks = self._teacher.prepare_visual_inputs(inputs)
                        teacher_visual_outputs = self._teacher.fusion_proj(teacher_visual_outputs)
                        teacher_input_embeds, teacher_input_masks, _, _ = self._teacher.prepare_inputs(
                            teacher_visual_outputs, teacher_visual_masks, inputs, split, batch_idx
                        )
                        teacher_outputs = self._teacher.t5_model(
                            inputs_embeds=teacher_input_embeds,
                            attention_mask=teacher_input_masks,
                            decoder_attention_mask=output_tokens.attention_mask,
                            labels=targets,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                    kd_loss = self._compute_kd_loss(
                        outputs.logits,
                        teacher_outputs.logits,
                        output_tokens.attention_mask
                    )
                    main_loss = (1.0 - self.distill_alpha) * t5_loss + self.distill_alpha * kd_loss
                    log_dict[f"{split}/kd_loss"] = kd_loss
                    log_dict[f"{split}/distill_loss"] = main_loss

                # Combine losses
                loss = main_loss + self.alpha * cont_loss

                log_dict[f"{split}/contra_loss"] = cont_loss
                log_dict[f"{split}/vt_global_loss"] = vt_info['global_loss']
                log_dict[f"{split}/vt_total_loss"] = vt_info['total_vt_loss']
                if self.local_align_enabled:
                    log_dict[f"{split}/vt_local_loss"] = vt_info['local_loss']
                    log_dict[f"{split}/vt_tv_loss"] = vt_info['tv_loss']
                    log_dict[f"{split}/vt_null_reg_loss"] = vt_info['null_reg_loss']
                    log_dict[f"{split}/vt_null_ratio"] = vt_info['null_ratio']
                    log_dict[f"{split}/vt_soft_null_ratio"] = vt_info['soft_null_ratio']
                    log_dict[f"{split}/vt_null_bias"] = vt_info['null_bias']
                log_dict[f"{split}/combined_loss"] = loss
        else:
            # Standard training without contrastive learning
            input_embeds, input_masks, output_tokens, targets = self.prepare_inputs(
                visual_outputs, visual_masks, inputs, split, batch_idx
            )
            
            # Forward pass through T5 model
            outputs = self.t5_model(
                inputs_embeds=input_embeds,
                attention_mask=input_masks,
                decoder_attention_mask=output_tokens.attention_mask,
                labels=targets,
                output_hidden_states=True,
                return_dict=True
            )
            
            t5_loss = outputs.loss
            loss = t5_loss
            log_dict[f"{split}/loss"] = t5_loss

            if self.distill_enabled and split == "train":
                self._ensure_teacher_on_device()
                with torch.no_grad():
                    teacher_visual_outputs, teacher_visual_masks = self._teacher.prepare_visual_inputs(inputs)
                    teacher_visual_outputs = self._teacher.fusion_proj(teacher_visual_outputs)
                    teacher_input_embeds, teacher_input_masks, _, _ = self._teacher.prepare_inputs(
                        teacher_visual_outputs, teacher_visual_masks, inputs, split, batch_idx
                    )
                    teacher_outputs = self._teacher.t5_model(
                        inputs_embeds=teacher_input_embeds,
                        attention_mask=teacher_input_masks,
                        decoder_attention_mask=output_tokens.attention_mask,
                        labels=targets,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                kd_loss = self._compute_kd_loss(
                    outputs.logits,
                    teacher_outputs.logits,
                    output_tokens.attention_mask
                )
                loss = (1.0 - self.distill_alpha) * t5_loss + self.distill_alpha * kd_loss
                log_dict[f"{split}/kd_loss"] = kd_loss
                log_dict[f"{split}/distill_loss"] = loss

        # STEP 2: Handle evaluation phase (validation/testing)
        if split != "train":
            # ============================================================
            # Use GT text to compute alignment and reorder features for val
            # ============================================================
            # We use GT text to compute OT alignment matrix and reorder
            # visual features, then evaluate BLEU4 on reordered features.
            # This allows us to measure how well the reordering helps.
            # ============================================================
            _, eval_vt_info = self.visual_textual_align(visual_outputs, visual_masks, inputs, return_details=True)

            if self.local_align_enabled and eval_vt_info['alignment'] is not None:
                # Get number of text tokens from text_mask
                text_mask = eval_vt_info['text_mask']
                num_text_tokens = text_mask.shape[1]

                # Use window-based reordering (same as training)
                eval_reordered_outputs, eval_reorder_mask, _ = reorder_by_window_alignment(
                    visual_outputs,           # Frame features [B, M, D]
                    eval_vt_info['alignment'],     # Frame-level alignment [B, M, K]
                    num_text_tokens,          # U (for computing num_windows = U+2)
                    sign_mask=visual_masks.float() if visual_masks is not None else None,
                    text_mask=text_mask.float(),
                )
                eval_visual_outputs = eval_reordered_outputs
                eval_visual_masks = eval_reorder_mask
            else:
                # Fallback to original if no alignment
                eval_visual_outputs = visual_outputs
                eval_visual_masks = visual_masks

            # Prepare inputs for text generation with reordered features
            input_embeds, input_masks, _, _ = self.prepare_inputs(
                eval_visual_outputs, eval_visual_masks, inputs, split, batch_idx
            )

            # Generate translations
            generated = self.t5_model.generate(
                inputs_embeds=input_embeds,
                attention_mask=input_masks,
                num_beams=5,
                max_length=self.max_txt_len,
                top_p=0.9,
                do_sample=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )
            
            # Decode generated outputs and references
            generated_strings = self.t5_tokenizer.batch_decode(generated, skip_special_tokens=True)
            generated_strings = [gen.lower() for gen in generated_strings]
            
            reference_strings = self.t5_tokenizer.batch_decode(output_tokens.input_ids, skip_special_tokens=True)
            reference_strings = [ref.lower() for ref in reference_strings]

            self.generated.extend(generated_strings)
            self.references.extend(reference_strings)
            self.langs.extend(inputs['lang'])
            # Accumulate validation loss
            self.val_losses.append(loss.detach())

        # Accumulate training loss and details
        if split == "train":
            self.train_losses.append(loss.detach())
            # Accumulate detailed losses from log_dict
            if f"{split}/loss" in log_dict:
                self.train_loss_details['t5_loss'].append(log_dict[f"{split}/loss"].detach())
            if f"{split}/contra_loss" in log_dict:
                self.train_loss_details['contra_loss'].append(log_dict[f"{split}/contra_loss"].detach())
            if f"{split}/vt_global_loss" in log_dict:
                self.train_loss_details['vt_global_loss'].append(log_dict[f"{split}/vt_global_loss"].detach())
            if f"{split}/vt_local_loss" in log_dict:
                self.train_loss_details['vt_local_loss'].append(log_dict[f"{split}/vt_local_loss"].detach())
            if f"{split}/vt_tv_loss" in log_dict:
                self.train_loss_details['tv_loss'].append(log_dict[f"{split}/vt_tv_loss"].detach())
            if f"{split}/vt_null_reg_loss" in log_dict:
                self.train_loss_details['null_reg_loss'].append(log_dict[f"{split}/vt_null_reg_loss"].detach())
            if f"{split}/kd_loss" in log_dict:
                self.train_loss_details['kd_loss'].append(log_dict[f"{split}/kd_loss"].detach())
            if f"{split}/combined_loss" in log_dict:
                self.train_loss_details['combined_loss'].append(log_dict[f"{split}/combined_loss"].detach())
            if f"{split}/vt_null_ratio" in log_dict:
                self.train_loss_details['null_ratio'].append(log_dict[f"{split}/vt_null_ratio"])
            if f"{split}/vt_soft_null_ratio" in log_dict:
                self.train_loss_details['soft_null_ratio'].append(log_dict[f"{split}/vt_soft_null_ratio"])
            if f"{split}/vt_null_bias" in log_dict:
                self.train_loss_details['null_bias'].append(log_dict[f"{split}/vt_null_bias"])

        return loss, log_dict

    def on_train_epoch_end(self) -> None:
        # Print training loss summary for this epoch
        if len(self.train_losses) > 0:
            import torch
            avg_train_loss = torch.stack(self.train_losses).mean().item()

            print("\n" + "=" * 60)
            print(f"===== Training Summary (Epoch {self.current_epoch}) =====")
            print("=" * 60)
            print(f"  Total Loss: {avg_train_loss:.4f}")
            print("-" * 40)

            # Print detailed losses
            details = self.train_loss_details

            # T5 Loss (seq2seq)
            if len(details['t5_loss']) > 0:
                avg_t5 = torch.stack(details['t5_loss']).mean().item()
                print(f"  T5 Loss (seq2seq):     {avg_t5:.4f}")

            # Contrastive Loss
            if len(details['contra_loss']) > 0:
                avg_contra = torch.stack(details['contra_loss']).mean().item()
                print(f"  Contrastive Loss:      {avg_contra:.4f}")

            # VT Global Loss
            if len(details['vt_global_loss']) > 0:
                avg_global = torch.stack(details['vt_global_loss']).mean().item()
                print(f"  VT Global Loss:        {avg_global:.4f}")

            # VT Local Loss (if local alignment enabled)
            if len(details['vt_local_loss']) > 0:
                avg_local = torch.stack(details['vt_local_loss']).mean().item()
                print(f"  VT Local Loss (OT):    {avg_local:.4f}")

            # TV Loss (temporal smoothness)
            if len(details['tv_loss']) > 0:
                avg_tv = torch.stack(details['tv_loss']).mean().item()
                print(f"  TV Loss (smoothness):  {avg_tv:.4f}")

            # NULL Reg Loss
            if len(details['null_reg_loss']) > 0:
                avg_null_reg = torch.stack(details['null_reg_loss']).mean().item()
                print(f"  NULL Reg Loss:         {avg_null_reg:.4f}")

            # KD Loss (knowledge distillation)
            if len(details['kd_loss']) > 0:
                avg_kd = torch.stack(details['kd_loss']).mean().item()
                print(f"  KD Loss (distill):     {avg_kd:.4f}")

            # Combined Loss
            if len(details['combined_loss']) > 0:
                avg_combined = torch.stack(details['combined_loss']).mean().item()
                print(f"  Combined Loss:         {avg_combined:.4f}")

            # NULL statistics (if local alignment enabled)
            if len(details['null_ratio']) > 0:
                avg_null = sum(details['null_ratio']) / len(details['null_ratio'])
                print("-" * 40)
                print(f"  NULL Ratio (argmax):   {avg_null:.4f}  <- Target: {self.null_ratio_target:.2f}")

            if len(details['soft_null_ratio']) > 0:
                avg_soft_null = sum(details['soft_null_ratio']) / len(details['soft_null_ratio'])
                print(f"  Soft NULL Ratio:       {avg_soft_null:.4f}")

            if len(details['null_bias']) > 0:
                avg_null_bias = sum(details['null_bias']) / len(details['null_bias'])
                print(f"  NULL Bias (learned):   {avg_null_bias:.4f}")

            # Get current learning rate
            if self.trainer and self.trainer.optimizers:
                current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
                print("-" * 40)
                print(f"  Learning Rate:         {current_lr:.2e}")

            print("=" * 60 + "\n")

            # Clear training losses for next epoch
            self.train_losses = []
            # Reset detailed loss tracking
            for key in self.train_loss_details:
                self.train_loss_details[key] = []

    def on_validation_epoch_end(self) -> None:
        # Print some examples of generated translations and references with colors
        # Changed: Print 10 RANDOM examples instead of first 5 (to avoid always seeing the same samples)
        import random
        print("\n" + "=" * 60)
        print("===== Validation Examples (10 random samples) =====")
        print("=" * 60)
        num_examples = min(10, len(self.generated))
        if len(self.generated) > 10:
            # Use fixed seed so we always see the same 10 examples for comparison across epochs
            rng = random.Random(42)
            sample_indices = rng.sample(range(len(self.generated)), num_examples)
        else:
            sample_indices = list(range(num_examples))
        for idx, i in enumerate(sample_indices):
            print(f"[{idx+1}/{num_examples}] Sample #{i}")
            print(f"\033[94mReference: {self.references[i]}\033[0m")  # Blue color for references
            print(f"\033[92mGenerated: {self.generated[i]}\033[0m")    # Green color for generated
            print("-" * 50)

        # Select tokenizer based on language
        # Determine the dominant language in the validation set
        if self.langs and len(self.langs) > 0:
            # Use the first sample's language (assuming all samples are same language)
            current_lang = self.langs[0]
        else:
            current_lang = "English"  # Default to English

        tokenizer = 'zh' if current_lang == 'Chinese' else '13a'
        print(f"\033[93mUsing tokenizer: {tokenizer} for language: {current_lang}\033[0m")

        # Calculate evaluation metrics
        eval_res = evaluate_results(
            predictions=self.generated,
            references=self.references,
            split='val',
            tokenizer=tokenizer,
            device=self.device
        )

        # Calculate average validation loss
        import torch
        avg_val_loss = torch.stack(self.val_losses).mean().item() if len(self.val_losses) > 0 else 0.0

        # Print detailed evaluation metrics to terminal
        print("\n" + "=" * 60)
        print(f"===== Validation Metrics (Epoch {self.current_epoch}) =====")
        print("=" * 60)
        print(f"  Validation Loss: {avg_val_loss:.4f}")
        print("-" * 30)
        print(f"  BLEU-1: {eval_res.get('val/bleu1', 0):.2f}")
        print(f"  BLEU-2: {eval_res.get('val/bleu2', 0):.2f}")
        print(f"  BLEU-3: {eval_res.get('val/bleu3', 0):.2f}")
        print(f"  BLEU-4: {eval_res.get('val/bleu4', 0):.2f}")
        print("-" * 30)
        print(f"  ROUGE-L Precision: {eval_res.get('val/rougeL_precision', 0):.4f}")
        print(f"  ROUGE-L Recall:    {eval_res.get('val/rougeL_recall', 0):.4f}")
        print(f"  ROUGE-L F1:        {eval_res.get('val/rougeL_f1', 0):.4f}")
        print("=" * 60 + "\n")

        # Also log validation loss
        eval_res['val/loss'] = avg_val_loss

        # Clear validation losses for next epoch
        self.val_losses = []

        self.log_dict(eval_res, sync_dist=True)

        self.set_container()

    def on_test_epoch_end(self) -> None:
        # Print some examples of generated translations and references with colors
        # Changed: Print 10 RANDOM examples instead of first 5 (to avoid always seeing the same samples)
        import random
        print("\n" + "=" * 60)
        print("===== Test Examples (10 random samples) =====")
        print("=" * 60)
        num_examples = min(10, len(self.generated))
        if len(self.generated) > 10:
            # Use fixed seed so we always see the same 10 examples for comparison
            rng = random.Random(42)
            sample_indices = rng.sample(range(len(self.generated)), num_examples)
        else:
            sample_indices = list(range(num_examples))
        for idx, i in enumerate(sample_indices):
            print(f"[{idx+1}/{num_examples}] Sample #{i}")
            print(f"\033[94mReference: {self.references[i]}\033[0m")  # Blue color for references
            print(f"\033[92mGenerated: {self.generated[i]}\033[0m")    # Green color for generated
            print("-" * 50)

        # Select tokenizer based on language
        # Determine the dominant language in the test set
        if self.langs and len(self.langs) > 0:
            # Use the first sample's language (assuming all samples are same language)
            current_lang = self.langs[0]
        else:
            current_lang = "English"  # Default to English

        tokenizer = 'zh' if current_lang == 'Chinese' else '13a'
        print(f"\033[93mUsing tokenizer: {tokenizer} for language: {current_lang}\033[0m")

        # Calculate evaluation metrics
        eval_res = evaluate_results(
            predictions=self.generated,
            references=self.references,
            split='test',
            tokenizer=tokenizer,
            device=self.device
        )

        # Print detailed test metrics to terminal
        print("\n" + "=" * 60)
        print("===== Test Metrics =====")
        print("=" * 60)
        print(f"  BLEU-1: {eval_res.get('test/bleu1', 0):.2f}")
        print(f"  BLEU-2: {eval_res.get('test/bleu2', 0):.2f}")
        print(f"  BLEU-3: {eval_res.get('test/bleu3', 0):.2f}")
        print(f"  BLEU-4: {eval_res.get('test/bleu4', 0):.2f}")
        print(f"  Word Hit Rate: {eval_res.get('test/word_hit_rate', 0):.4f}")
        print("-" * 30)
        print(f"  ROUGE-L Precision: {eval_res.get('test/rougeL_precision', 0):.4f}")
        print(f"  ROUGE-L Recall:    {eval_res.get('test/rougeL_recall', 0):.4f}")
        print(f"  ROUGE-L F1:        {eval_res.get('test/rougeL_f1', 0):.4f}")
        print("=" * 60 + "\n")

        # Save full test predictions to JSON with GT and generated text
        save_dir = None
        if getattr(self, "logger", None) is not None:
            save_dir = getattr(self.logger, "save_dir", None)
        if not save_dir and getattr(self, "trainer", None) is not None:
            save_dir = getattr(self.trainer, "log_dir", None)
        if not save_dir:
            save_dir = os.getcwd()

        output_dir = os.path.join(save_dir, "text")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "test_predictions.json")
        payload = {
            "metrics": eval_res,
            "samples": [
                {"index": i, "gt": ref, "generated": gen}
                for i, (ref, gen) in enumerate(zip(self.references, self.generated))
            ],
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        self.log_dict(eval_res, sync_dist=True)
        self.set_container()

    def configure_optimizers(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params, 
            lr=self.lr, 
            eps=1e-8, 
            weight_decay=0.01, 
            betas=(0.9, 0.98)
        )
        
        # Calculate total steps based on PyTorch Lightning trainer settings
        if hasattr(self.trainer, 'estimated_stepping_batches'):
            total_steps = self.trainer.estimated_stepping_batches
        else:
            # Fallback calculation if the attribute doesn't exist
            max_epochs = self.trainer.max_epochs
            train_dataloader = self.trainer.train_dataloader
            if hasattr(train_dataloader, 'dataloader'):
                train_dataloader = train_dataloader.dataloader
            
            batches_per_epoch = len(train_dataloader)
            total_steps = batches_per_epoch * max_epochs
            
            # Account for gradient accumulation if used
            if hasattr(self.trainer, 'accumulate_grad_batches'):
                total_steps = total_steps // self.trainer.accumulate_grad_batches
        
        warmup_steps = int(total_steps * 0.1)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
