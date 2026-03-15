Peter - Phiscal stuff: Leds, speakers, Camera, Wires, Door, etc
Rory - Code stuff: Getting everything working together. Recieves a boolean wheather face or not and deals with it. Motion sensor to find if a person
Mark - AI shit: Return a boolean wether a face is recognized or not

**Creating an AI Facial Recognition Door Opener: A Step-by-Step Plan**

---

### Overview
This project involves developing a system that utilizes AI for facial recognition to control access to a door. The system will use a camera to capture facial images, process them using AI algorithms, and allow or deny entry based on recognized faces.

---

### Project Phases

#### 1. **Requirements Gathering**
   - Define user needs and system requirements.
   - Determine the hardware specifications (camera, microcontroller, etc.).
   - Decide on the user interface (app, web interface, etc.).
   - Outline security protocols (data protection, unauthorized access).

---

#### 2. **System Design**
   - **Hardware Components:**
     - Camera (e.g., Raspberry Pi Camera Module).
     - Microcontroller or single-board computer (e.g., Raspberry Pi, Arduino).
     - Access control hardware (solenoid lock, relay).
     - Power supply.
     - Door opener.
     - LED to say varified
     - Speaker to say verified
   - **Software Components:**
     - AI libraries (OpenCV, TensorFlow, or similar).
     - Database to store recognized faces (SQLite, MySQL).
     - Connect all the hardware together

---

#### 3. **Implementation**
   - **Hardware Setup:**
     - Install camera and connect to the microcontroller.
     - Set up the locking mechanism.
   - **Software Development:**
     - Develop facial recognition algorithms using OpenCV.
     - Create a database to store user images.
     - Develop the control software to open the door based on recognition.
     - Implement user interface for adding/removing users.

---

### Considerations
- **Privacy and Security:** Ensure compliance with regulations regarding personal data storage and processing.
- **Performance:** Optimize the facial recognition algorithms for speed and accuracy.
- **User Experience:** Make the interface intuitive and easy to use.

---

### Conclusion
This plan outlines a comprehensive approach to creating an AI facial recognition door opener. Each phase is critical to ensure the system is functional, secure, and user-friendly. Adjustments may be necessary as the project progresses, based on testing and user feedback.
