#!/usr/bin/env bash
set -euo pipefail

# Deploy a new image revision to the existing ECS Express service.
# Run this after scripts/push_to_ecr.sh has pushed the requested image tag.

AWS_REGION="${AWS_REGION:-eu-north-1}"
ECR_REPOSITORY="${ECR_REPOSITORY:-rain-tomorrow-australia}"
IMAGE_TAG="${IMAGE_TAG:-api-v1}"
ECS_CLUSTER="${ECS_CLUSTER:-default}"
ECS_SERVICE="${ECS_SERVICE:-rain-tomorrow-api}"

command -v aws >/dev/null 2>&1 || {
  echo "Error: AWS CLI is required." >&2
  exit 1
}

# Prevent Git Bash/MSYS from rewriting Unix-style AWS CLI arguments such as /health.
export MSYS_NO_PATHCONV=1
export AWS_PAGER=""
export AWS_DEFAULT_REGION="$AWS_REGION"

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text --region "$AWS_REGION")"
IMAGE_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPOSITORY}:${IMAGE_TAG}"
SERVICE_ARN="arn:aws:ecs:${AWS_REGION}:${AWS_ACCOUNT_ID}:service/${ECS_CLUSTER}/${ECS_SERVICE}"

printf 'AWS account: %s\n' "$AWS_ACCOUNT_ID"
printf 'AWS region:  %s\n' "$AWS_REGION"
printf 'Image:       %s\n' "$IMAGE_URI"
printf 'ECS service: %s\n' "$SERVICE_ARN"

# Fail early if the requested tag has not been pushed to ECR.
aws ecr describe-images \
  --repository-name "$ECR_REPOSITORY" \
  --image-ids "imageTag=${IMAGE_TAG}" \
  --region "$AWS_REGION" \
  --no-cli-pager >/dev/null

# This script updates an existing ECS Express service; initial creation is documented in README.md.
aws ecs describe-express-gateway-service \
  --service-arn "$SERVICE_ARN" \
  --region "$AWS_REGION" \
  --no-cli-pager >/dev/null

aws ecs update-express-gateway-service \
  --service-arn "$SERVICE_ARN" \
  --primary-container "{\"image\":\"${IMAGE_URI}\",\"containerPort\":8000}" \
  --health-check-path "/health" \
  --monitor-resources DEPLOYMENT \
  --monitor-mode TEXT-ONLY \
  --region "$AWS_REGION" \
  --no-cli-pager

printf '\nDeployment update submitted. Check service status and /health before using the new revision.\n'
