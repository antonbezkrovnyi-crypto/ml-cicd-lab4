pipeline {
  agent any
  environment {
    TAG = "${env.BRANCH_NAME}-${env.BUILD_NUMBER}"
  }
  stages {
    stage('Build') {
      steps {
        sh 'docker build -t ml-app:$TAG .'
      }
    }
    stage('Test') {
      steps {
        sh 'docker run --rm ml-app:$TAG pytest'
      }
    }
  }
}