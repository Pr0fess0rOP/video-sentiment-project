# REPLACE WITH YOUR OWN VALUES WHERE YOU SEE 'AWSCODE'
from sagemaker.pytorch import PyTorchModel
import sagemaker


def deploy_endpoint():
    sagemaker.Session()
    
    #AWSCODE 
    role = "YOUR_video-sentiment-model-deploy-endpoint-role_ARN"

    #AWSCODE
    model_uri = "s3://YOUR_BUCKET_NAME/inference/model.tar.gz"
    

    model = PyTorchModel(
        model_data=model_uri,
        role=role,
        framework_version="2.5.1",
        py_version="py311",
        entry_point="inference.py",
        source_dir=".",
        name="video-sentiment-model-inference",
    )

    predictor = model.deploy(
        initial_instance_count=1,
        instance_type="ml.g5.xlarge",
        endpoint_name="video-sentiment-model-endpoint",
    )


if __name__ == "__main__":
    deploy_endpoint()

'''
## Flow of AWS:

# Download tensorboard logs and model.pth to run local inference:

1. Open CMD in deployement folder and run:
    'aws s3 cp s3://TEMP_BUCKET_NAME/pytorch-training-{exact_datetime_you_ran_training_job}/output/model.tar.gz ./model'
    'tar -xzf model/model.tar.gz'
    Delete the gz file
    
2. Open CMD in root and run:
    'aws s3 sync s3://YOUR_BUCKET_NAME/tensorboard/ ./tensorboard_logs'
    'tensorboard --logdir tensorboard_logs'
    
# Deploy Model as endpoint on sagemaker:

1. Create 'video-sentiment-model-deploy-endpoint-role' with 'video-sentiment-model-deploy-endpoint-s3-policy'
    // This role is used to deploy the model endpoint on SageMaker
    video-sentiment-model-deploy-endpoint-role {
        polocies: {
            AmazonSageMakerFullAccess,
            CloudWatchLogsFullAccess,
            video-sentiment-model-deploy-endpoint-s3-policy,
        }
    }

    // This policy allows to
    // add, delete, retrieve and list objects of S3 bucket
    video-sentiment-model-deploy-endpoint-s3-policy {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "VisualEditor0",
                "Effect": "Allow",
                "Action": [
                    "s3:PutObject",
                    "s3:GetObject",
                    "s3:ListBucket",
                    "s3:DeleteObject"
                ],
                "Resource": [
                    "arn:aws:s3:::YOUR_BUCKET_NAME",
                    "arn:aws:s3:::YOUR_BUCKET_NAME/*"
                ]
            }
        ]
    }
    
2. Open CMD in root and run:
    'aws s3 cp s3://TEMP_BUCKET_NAME/pytorch-training-{exact_datetime_you_ran_training_job}/output/model.tar.gz s3://YOUR_BUCKET_NAME/inference/'
    
3. Open CMD in deployment folder and run:
    'python deploy_endpoint.py'
    
4. Create a user in IAM 'video-sentiment-model-website-invoke-user' with 'video-sentiment-website-invoke-user-policy'

    // This user is used to when user uploads a video and 
    // calls the sagemaker endpoint
    video-sentiment-model-website-invoke-user {
        policies: {
            video-sentiment-website-invoke-user-policy,
        }
    }

    // This policy allows to 
    // add file to the inference folder on S3, 
    // send data to the model endpoint,
    video-sentiment-website-invoke-user-policy {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "s3:PutObject"
                ],
                "Resource": [
                    "arn:aws:s3:::YOUR_BUCKET_NAME/inference/*"
                ]
            },
            {
                "Effect": "Allow",
                "Action": [
                    "sagemaker:InvokeEndpoint"
                ],
                "Resource": [
                    "arn:aws:s3:::YOUR_video-sentiment-model-endpoint_ARN"
                ]
            }
        ]
    }
'''