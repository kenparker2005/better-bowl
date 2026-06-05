# Better Bowl App

Bowling coaching software that uses computer vision to analyze bowling videos and provide feedback to help bowlers improve their game.

## Overview

Better Bowl App is a comprehensive bowling coaching platform consisting of:
- **iOS App**: Records bowling videos on iPhone devices
- **Backend**: Processes videos using computer vision algorithms to analyze technique
- **Website**: Marketing site and user dashboard at [betterbowl.app](https://betterbowl.app)

The system analyzes bowling form, ball trajectory, pin interactions, and provides actionable feedback and analytics.

## Project Structure

```
better-bowl-app/
├── .cursor/              # Cursor IDE configuration and docs
├── bowling-dimensions/   # Standard bowling specifications (lanes, balls, pins)
├── test-videos/          # Test videos for CV development (Git LFS)
├── docs/                 # Development plans and documentation
├── backend/              # Python computer vision backend and API
├── ios/                  # iOS app for video capture
├── website/              # Website (betterbowl.app on PythonAnywhere)
└── scripts/              # Utility scripts
```

## Quick Start

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Website Setup
```bash
cd website
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

### iOS App
Open `ios/BetterBowl.xcodeproj` in Xcode (project file to be created).

### Git LFS Setup
For handling video files:
```bash
./scripts/setup-git-lfs.sh
```

## Technology Stack

- **Backend**: Python 3.11+, OpenCV, PyTorch/TensorFlow, FastAPI
- **iOS**: Swift 5.9+, SwiftUI, AVFoundation
- **Website**: Python (Flask) for PythonAnywhere hosting
- **Video Processing**: FFmpeg, OpenCV

## Documentation

- [Git Workflow](docs/git-workflow.md) - Feature branch and pull request procedures
- [Architecture](docs/architecture/) - System design and architecture
- [Computer Vision](docs/computer-vision/) - CV algorithms and implementation
- [API Design](docs/api-design/) - API specifications
- [Roadmap](docs/roadmap.md) - Project timeline and milestones

## Development Workflow

This project uses feature branches and pull requests for all development work. See [docs/git-workflow.md](docs/git-workflow.md) for detailed procedures.

### Quick Workflow
1. Create feature branch: `git checkout -b feature/your-feature`
2. Make changes and commit
3. Push branch: `git push origin feature/your-feature`
4. Create pull request for review
5. Merge after approval

## Key Components

### Bowling Dimensions
Standard USBC specifications for lanes, balls, and pins stored in JSON format. Used for calibrating computer vision algorithms.

### Test Videos
Videos tracked with Git LFS for developing and testing the measurement system. Future migration to AWS S3 planned.

### Backend
Python-based computer vision processing and REST API for video analysis.

### iOS App
Swift/SwiftUI application for recording bowling videos and displaying analysis results.

### Website
Flask-based website hosted on PythonAnywhere at betterbowl.app.

## Contributing

1. Follow the [Git Workflow](docs/git-workflow.md)
2. Create feature branches for all changes
3. Submit pull requests for review
4. Ensure tests pass before requesting review

## License

[To be determined]

## Contact

[To be added]
