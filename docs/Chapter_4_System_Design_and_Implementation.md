# Chapter 4: System Design and Implementation

**Project:** VidGuard AI — Intelligent CCTV Surveillance System  
**Institution:** NED University of Engineering and Technology

---

## 4.1 Introduction

Chapter 4 describes how VidGuard AI was designed and built. The work was carried out in two stages. The first stage is a supervised pipeline: video is analysed with object detection, tracking, and action recognition, and the results are stored so users can search and review them through a web interface. The second stage is a zero-shot vision-language pipeline: a separate program shows a live camera view and sends occasional still frames to a large language model that understands images, so unusual activity can be flagged without training a custom model for every scenario.

## 4.2 System Architecture

The system follows a simple client-server layout. The server side is built with FastAPI, which exposes a web API for uploading videos, starting live sessions, and fetching results. The user interface is a plain website made with HTML, CSS, and JavaScript; it runs in the browser and talks to the server over HTTP. Data is kept in a SQLite database on the same machine, while video files, saved frames, and short clip files sit in ordinary folders on disk. The browser loads videos and images from the server through a static file route.

Two kinds of input are supported. Users can upload an MP4 file from disk, or they can supply an RTSP address for a network camera. Heavy work—decoding video, running detection and tracking, and running the action model—runs in background worker processes. The main web application only accepts requests, starts workers, and returns status and results. That way the interface stays usable while long jobs run in the background.

## 4.3 Technology Stack

The frontend uses HTML for structure, CSS for layout and appearance, and JavaScript for behaviour such as uploads, polling for progress, and drawing charts. Chart.js is used to show simple analytics graphs.

The backend is written in Python. FastAPI provides the web API, and Uvicorn is used to run the application during development and testing.

SQLite holds all structured records in a single file database, which suits a prototype and keeps deployment simple.

Object detection uses YOLO11 through the Ultralytics library. Tracking uses ByteTrack, which is wired in through the same detection toolkit so each person can be followed across frames.

Action recognition uses an R3D-18 model with weights pretrained on the Kinetics-400 dataset, so common human actions can be recognised from short sequences of frames.

The vision-language part uses Google Gemini 1.5 Flash over the internet API when a key is configured. A local alternative can be used for demos without cloud access.

Video input and output rely on OpenCV, with the FFmpeg backend used for RTSP streams so that live feeds are handled reliably.

## 4.4 How the Pipeline Works

Three paths exist, each suited to a different use case.

When a user uploads an MP4 file, the server saves the file and starts a worker. The worker opens the video, steps through time at a controlled rate, runs YOLO11 and ByteTrack on each step, and builds short per-person clip buffers. Those clips are passed to R3D-18. Labels and confidence scores are combined with simple rules to assign severity. Frames, detections, events, and alerts are written to the database and to disk so the website can show them later.

When a user starts a live session with an RTSP link, another worker connects to the camera, reads frames in order, and runs the same detection, tracking, and action logic. Progress is still reported through the database so the same status and results pages can be used.

The zero-shot path is a standalone script, not part of the main web flow. It opens an RTSP stream in a desktop window, keeps drawing bounding boxes from YOLO, and every few seconds (about two seconds by default) encodes the latest frame as an image, sends it to Gemini with a fixed text prompt, and overlays the model’s JSON-style answer on the screen. Operators get a quick visual check without waiting for the full supervised pipeline to finish on the server.

## 4.5 Alert System

Alerts are meant to draw attention to moments that may need a human look. The system uses three severity levels: low, medium, and high. High and medium levels come mainly from the action recogniser when the predicted label and confidence suggest violence or strong motion, according to fixed rules in software. Separate rules raise alerts when more than three people appear in a single stored frame, or when average movement between frames is unusually large. Each alert is stored with a timestamp, a short reason string, and a path to an evidence image (or related frame). The website lists alerts and lets users open the linked video or image.

## 4.6 Database Design

Five tables organise the data. The **videos** table stores one row per uploaded file or live session: identifiers, file paths, status, progress counts, and optional error text. The **frames** table stores sampled still images from processing: which video they belong to, time in seconds, file path, and a compact list of detected objects for search and charts. The **detections** table stores finer detail per frame, such as label, score, box coordinates, and track id when available, for auditing and future extensions. The **events** table stores each recognised action episode: track id, action name, confidence, severity, optional clip path, and timestamps. The **alerts** table stores operator-facing notifications with reasons and links to evidence images. Together, these tables separate raw media metadata, visual snapshots, model outputs, and actionable warnings.

## 4.7 Key Challenges and Solutions

Live RTSP feeds often produce empty or broken frames at startup, or drop frames under poor network conditions. The live worker uses OpenCV’s FFmpeg backend, limits buffer size, discards a short burst of frames after opening the stream, and simply skips bad reads instead of stopping the whole job. Operators see progress resume once valid frames return.

The design targets ordinary PCs without a dedicated graphics card. Processing and saving rates are controlled through environment variables so users can lower frames-per-second values on the CPU and still get useful output, at the cost of temporal resolution.

Repeated alerts from the same person would overwhelm users. A four-second cooldown per track id prevents the action model from firing a new event for that person until the window has passed, while still allowing different tracks to be evaluated independently.

Cloud vision models do not always return clean text. The zero-shot script asks for strict JSON fields in the prompt, strips common formatting mistakes, and falls back to a safe “no alert” style message when parsing fails or the service errors.

If the action model cannot load (for example after a failed install or missing weights), the pipeline substitutes a low-confidence placeholder label so the rest of the system keeps running instead of crashing silently.

## 4.8 Chapter Summary

VidGuard AI combines a supervised web-backed pipeline for stored and live video with an optional zero-shot Gemini preview for rapid qualitative checks. Storage stays local, the stack is modest, and tuning parameters allow the system to run on consumer hardware without requiring a GPU for basic demonstrations and coursework evaluation.

---

*Source: aligned with the project repository (FastAPI backend, static frontend, workers, SQLite, `vision_pipeline.py`). For code-level detail see `docs/VidGuard_AI_Technical_Implementation_Report.docx` and `README.md`.*
