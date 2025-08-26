# REPLACE WITH YOUR OWN VALUES WHERE YOU SEE 'AWSCODE' 
from sagemaker.pytorch import PyTorch
from sagemaker.debugger import TensorBoardOutputConfig

# function to start training with SageMaker
def start_training():
    
    # configure TensorBoard output for AWS
    # AWSCODE
    tensorboard_config = TensorBoardOutputConfig(
        s3_output_path="s3://YOUR_BUCKET_NAME/tensorboard",
        container_local_output_path="/opt/ml/output/tensorboard"
    )

    # create a PyTorch estimator in sagemaker
    # AWSCODE
    estimator = PyTorch(
        entry_point="train.py",
        source_dir="training",
        role="YOUR_video-sentiment-model-execution-role_ARN",
        framework_version="2.5.1",
        py_version="py311",
        instance_count=1,
        instance_type="ml.g5.xlarge",
        hyperparameters={
            "batch-size": 32,
            "epochs": 25
        },
        tensorboard_config=tensorboard_config
    )

    # Start training
    # AWSCODE
    estimator.fit({
        "training": "s3://YOUR_BUCKET_NAME/dataset/train",
        "validation": "s3://YOUR_BUCKET_NAME/dataset/dev",
        "test": "s3://YOUR_BUCKET_NAME/dataset/test"
    })

# Call the function to start training
if __name__ == "__main__":
    start_training()



'''
## Flow of AWS:

# Setting up IAM and S3

1. Create a S3 Bucket YOUR_BUCKET_NAME. Create folder dataset, tensorboard and inference in YOUR_BUCKET_NAME
    YOUR_BUCKET_NAME
            ├── dataset
            ├── inference
            └── tensorboard
    
2. Set up CORS of YOUR_BUCKET_NAME:
    [
        {
            'AllowedHeaders': ["*"],
            'AllowedMethods': ["PUT", "POST", "GET"],
            'AllowedOrigins": ["*"],
            'ExposedHeaders": []
        }
    ]

3. Create 'video-sentiment-model-ec2-upload-role' 
    // This role is used to upload the data to S3 Bucket using EC2
    video-sentiment-model-ec2-upload-role {
        policies: {
            AmazonS3FullAccess,
        }
    }

4. Create 'video-sentiment-model-execution-role' with 'video-sentiment-model-execution-s3-policy'
    // This role is used to execute the training job on SageMaker
    video-sentimet-model-execution-role {
        policies: {
            AmazonSageMakerFullAccess,
            video-sentiment-model-execution-s3-policy,
        }
    }
    
    // This policy allows to 
    // retrieve list of objects in the S3 bucket,
    // add, delete and retrieve objects inside S3 bucket
    video-sentiment-model-execution-s3-policy {
        "Version": "2012-10-17",
        "Statement": [
            {   
                "Sid": "VisualEditor0",
                "Effect": "Allow",
                "Action": [
                    "s3:ListBucket",
                    "s3:GetObject",
                    "s3:PutObject",
                    "s3:DeleteObject"
                ],
                "Resource": [
                    "arn:aws:s3:::YOUR_BUCKET_NAME",
                    "arn:aws:s3:::YOUR_BUCKET_NAME/*"
                ]
            }
        ]
    }
    
5. Install AWS CLI on your system and configure it on your machine with a new user 'video-sentiment-model-user'
    video-sentiment-model-user {
        polocies: {
            AmazonSageMakerFullAccess,
            CloudWatchLogsFullAccess,
            AmazonEC2FullAccess,
            AmazonS3FullAccess
        }
    }
    
# Uploading data

1. We download and extract the data from MELD dataset in EC2 instance 
    (Linux, t3.micro, 50GB storage, Actions->Security->Modify IAM role->'video-sentiment-model-ec2-upload-role')

2. Copy that VM downloads to S3 bucket
    Below will be the folder structure for S3 at this point
        YOUR_BUCKET_NAME
            ├── dataset
            │   ├── train
            │   │   ├── train_sent_emo.csv
            │   │   └── train_splits (will have videos)
            │   ├── dev
            │   │   ├── dev_sent_emo.csv
            │   │   └── dev_splits_complete (will have videos)
            │   └── test
            │       ├── test_sent_emo.csv
            │       └── output_repeated_splits_test (will have videos)
            ├── inference
            └── tensorboard

3. Set Up CORS for your S3 bucket.

4. Run a Sagemaker training job using python train_sagemaker.py. 
    This will create an instance of a ml.g5.xlarge.
    This instance VM will use a temperary bucket to upload all the code inside training folder on local machine
    The sagemaker will create a docker file of that temperary training folder bucket
    This docker file will be run by sagemaker instance.
    This is called a training job creation
    This training job will get the data from YOUR_BUCKET_NAME to the training job.
    Once the training job finishes, it will save the model.pth file in YOUR_BUCKET_NAME.
    (This task will use the 'video-sentiment-model-execution-role')

5. Tensorboard logs will be created in the process of training job
    Clone those logs from S3 to local machine
    Run tesnorboard command to see all the logs visually
    
6. Next we go to deployment folder to deploy an endpoint for accessing model.pth
'''