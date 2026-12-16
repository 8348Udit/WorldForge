# WorldForge: Action-Conditioned Generative World Model Simulator

## Project Overview

WorldForge is a research-oriented Generative AI project that predicts future visual states of an interactive environment based on actions performed by an agent.

## Problem Statement

Traditional simulation systems rely on predefined rules to determine future environment states. WorldForge explores how neural networks can learn environment dynamics from visual observations and actions.

## Project Objectives

- Build an interactive grid-world simulation environment.
- Generate observation-action-next-observation datasets.
- Develop an action-conditioned neural world model.
- Predict future visual observations.
- Investigate temporal modelling using CNN and ConvGRU.
- Evaluate prediction quality and multi-step rollouts.
- Develop an interactive demonstration application.

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Environment | MiniGrid, Gymnasium |
| Image Processing | Pillow, OpenCV |
| Model Architecture | CNN, Action Embedding, ConvGRU |
| Evaluation | MSE, PSNR, SSIM |
| Interface | Streamlit |
| Development | Google Colab |
| Version Control | Git and GitHub |

## Proposed Architecture

1. Environment generates visual observations.
2. Dataset generator records observations and actions.
3. CNN encoder extracts visual features.
4. Action embedding represents the selected action.
5. Feature fusion and temporal modelling learn environment dynamics.
6. CNN decoder predicts the next visual observation.
7. Evaluation modules measure prediction quality.

## Dataset Strategy

MiniGrid will be used as the primary environment for generating controlled observation-action-next-observation transitions.

A held-out set of environment layouts will be used to investigate generalization.

BAIR Robot Pushing is a possible secondary research dataset, subject to storage and computational feasibility.

## Development Plan

- Phase 1: Days 1-10 - Research, environment, dataset and initial prototype.
- Phase 2: Days 11-20 - Model improvements, experiments, interface and final demonstration.

See DEVELOPMENT_LOG.md for daily progress.

## Current Development Status

- Project planning completed.
- Google Colab configured.
- NVIDIA Tesla T4 GPU verified.
- GitHub repository connected.
- Model implementation pending.
- Dataset generation pending.

## Hardware

- Google Colab
- NVIDIA Tesla T4 GPU
- CUDA-enabled PyTorch

## Research Integrity

Experimental results will be reported only after actual execution. Pretrained inference, model training and simulated demonstrations will be clearly distinguished.

## Project Status

Under Development.
