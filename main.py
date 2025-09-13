import tkinter
import cv2
import time
import pymysql
import numpy as np
from tkinter import *
from tkinter import simpledialog
import face_recognition as fr
from datetime import datetime
from tkinter import messagebox
import os
from threading import Thread
from PIL import Image , ImageTk
import settings as st
import credentials as cr
# The LoginSystem class
class LoginSystem:
    def __init__(self, root):
        # Window settings
        self.window = root
        self.window.title("Login System")
        self.window.geometry("780x480")  #780x480
        self.window.config(bg=st.color1)
        self.window.resizable(width = False, height = False)

        # Declaring a variable with a default value
        self.status = False

         # Left Frame
        self.frame1 = Frame(self.window, bg=st.color1)
        self.frame1.place(x=0, y=0, width=540, relheight = 1)

        # Right Frame
        self.frame2 = Frame(self.window, bg = st.color2)
        self.frame2.place(x=540,y=0,relwidth=1, relheight=1)

        # Calling the function called buttons()
        self.buttons()

    # A Function to display buttons in the right frame
    def buttons(self):
        loginButton = Button(self.frame2, text="Login", font=(st.font3, 12), bd=2, cursor="hand2",
                             width=7, command=self.loginEmployee)
        loginButton.place(x=74, y=40)

        registerButton = Button(self.frame2, text="Register", font=(st.font3, 12), bd=2, cursor="hand2",
                                width=7, command=self.adminPanel)
        registerButton.place(x=74, y=100)

        clearButton = Button(self.frame2, text="Clear", font=(st.font3, 12), bd=2, cursor="hand2",
                             width=7, command=self.clearScreen)
        clearButton.place(x=74, y=160)

        exitButton = Button(self.frame2, text="Exit", font=(st.font3, 12), bd=2, cursor="hand2",
                            width=7, command=self.exit)
        exitButton.place(x=74, y=220)

    # A Function to login into the system through face recognition method 
    def loginEmployee(self):
        # Clear the screen first
        self.clearScreen()

        exclude_names = ['Unknown', 'HOD', 'Principal']

        class VideoStream:
            def __init__(self, stream):
                self.video = cv2.VideoCapture(stream)
                # Setting the FPS for the video stream
                self.video.set(cv2.CAP_PROP_FPS, 15)

                if self.video.isOpened() is False:
                    print("Can't accessing the webcam stream.")
                    exit(0)

                self.grabbed, self.frame = self.video.read()

                self.stopped = True

                self.thread = Thread(target=self.update)
                self.thread.daemon = True

            def start(self):
                self.stopped = False
                self.thread.start()
                # message box to send msg of how to close window
                messagebox.showinfo('TIP', 'PRESS Q TO CLOSE CAMERA')


            def update(self):
                while True:
                    if self.stopped is True:
                        break
                    self.grabbed, self.frame = self.video.read()

                self.video.release()

            def read(self):
                return self.frame

            def stop(self):
                self.stopped = True

        def encode_faces():
            encoded_data = {}

            for dirpath, dnames, fnames in os.walk("./Images"):
                for f in fnames:
                    if f.endswith(".jpg") or f.endswith(".png"):
                        face = fr.load_image_file("Images/" + f)
                        encoding = fr.face_encodings(face)[0]
                        encoded_data[f.split(".")[0]] = encoding

            # return encoded data of images
            return encoded_data

        def Attendance(name):
            # It will get the current date
            today = time.strftime('%d_%m_%Y')
            # To create a file if it doesn't exists
            f = open(f'Records/record_{today}.csv', 'a')
            f.close()

            # It will read the CSV file and check if the name
            # is already present there or not.
            # If the name doesn't exist there, it'll be added
            # to a list called 'names'
            with open(f'Records/record_{today}.csv', 'r') as f:
                data = f.readlines()
                names = []
                for line in data:
                    entry = line.split(',')
                    names.append(entry[0])

            # It will check it the name is in the list 'names'
            # or not. If not then, the name will be added to
            # the CSV file along with the entering time
            with open(f'Records/record_{today}.csv', 'a') as fs:
                if name not in names:
                    current_time = time.strftime('%H:%M:%S')
                    if name not in exclude_names:
                        fs.write(f"\n{name}, {current_time}")

        if __name__ == "__main__":
            faces = encode_faces()
            encoded_faces = list(faces.values())
            faces_name = list(faces.keys())
            video_frame = True

            # Initialize and start multi-thread video input
            # stream from the WebCam.
            # 0 refers to the default WebCam
            video_stream = VideoStream(stream=0)
            video_stream.start()

            while True:
                if video_stream.stopped is True:
                    break
                else:
                    frame = video_stream.read()

                    if video_frame:
                        face_locations = fr.face_locations(frame)
                        unknown_face_encodings = fr.face_encodings(frame, \
                                                                   face_locations)

                        face_names = []
                        for face_encoding in unknown_face_encodings:
                            # Comapring the faces
                            matches = fr.compare_faces(encoded_faces, \
                                                       face_encoding)
                            name = "Unknown"

                            face_distances = fr.face_distance(encoded_faces, \
                                                              face_encoding)
                            best_match_index = np.argmin(face_distances)
                            if matches[best_match_index]:
                                name = faces_name[best_match_index]

                            face_names.append(name)

                    video_frame = not video_frame

                    for (top, right, bottom, left), name in zip(face_locations, \
                                                                face_names):
                        # Draw a rectangular box around the face
                        cv2.rectangle(frame, (left - 20, top - 20), (right + 20, \
                                                                     bottom + 20), (0, 255, 0), 2)
                        # Draw a Label for showing the name of the person
                        cv2.rectangle(frame, (left - 20, bottom - 15), \
                                      (right + 20, bottom + 20), (0, 255, 0), cv2.FILLED)
                        font = cv2.FONT_HERSHEY_DUPLEX
                        # Showing the name of the detected person through
                        # the WebCam
                        cv2.putText(frame, name, (left - 20, bottom + 15), \
                                    font, 0.85, (255, 255, 255), 2)

                        # Call the function for attendance
                        Attendance(name)

                # delay for processing a frame
                delay = 0.04
                time.sleep(delay)

                cv2.imshow('frame', frame)
                key = cv2.waitKey(1)
                # Press 'q' for stop the executing of the program
                if key == ord('q'):
                    break

            video_stream.stop()

            # closing all windows
            cv2.destroyAllWindows()

        # Calling a function to show the status after entering an employee
        self.employeeEntered()

    # A Function to check if the user id of the detected face is matching 
    # with the database or not. If yes, the function returns the value True.
    def isPresent(self, UID):
        try:
            connection = pymysql.connect(host=cr.host, user=cr.username, password=cr.password,
                                         database=cr.database)
            curs = connection.cursor()
            curs.execute("select * from employee_register where uid=%s", UID)
            row = curs.fetchone()

            if row == None:
                pass
            else:
                connection.close()
                return True
        except Exception as e:
                messagebox.showerror("Error!",f"Error due to {str(e)}",parent=self.window)

    # A Function to display the entering time of the employee after his/her
    # face is identified.
    def employeeEntered(self):
        # Clear the screen first
        self.clearScreen()
        # Reset the value of self.status varible 
        self.status = False

        heading = Label(self.frame1, text="Login System", font=(st.font4, 30, "bold"),
                        bg=st.color1, fg=st.color3)
        heading.place(x=140, y=30)
        
        # Getting the current time
        now = datetime.now()

        label1 = Label(self.frame1, text="You Entered: ", font=(st.font1, 18, "bold"),
                       bg=st.color1, fg=st.color3)
        label1.place(x=40, y=120)

        # Display the current time on the Tkinter window
        timeLabel = Label(self.frame1, text=now, font=(st.font1, 16),
                          bg=st.color1, fg=st.color3)
        timeLabel.place(x=190, y=123)

    # A Function to display widgets for Admin Login
    def adminPanel(self):
        # Clear the screen first
        self.clearScreen()

        heading = Label(self.frame1, text="Admin Panel", font=(st.font4, 30, "bold"),
                        bg=st.color1, fg=st.color3)
        heading.place(x=140, y=30)

        usernameLabel = Label(self.frame1, text="User Name", font=(st.font1, 18),
                              bg=st.color1, fg=st.color3)
        usernameLabel.place(x=40, y=120)

        self.userName = Entry(self.frame1, font=(st.font2, 15), width=20,
                              bg=st.color4, fg=st.color1)
        self.userName.place(x=160, y=123)

        passwordLabel = Label(self.frame1, text="Password", font=(st.font1, 18),
                              bg=st.color1, fg=st.color3)
        passwordLabel.place(x=40, y=180)

        # Password Entry Box
        self.password = Entry(self.frame1, show="*",  font=(st.font2, 15), width=20,
                              bg=st.color4, fg=st.color1)
        self.password.place(x=160, y=183)

        loginButton = Button(self.frame1, text="Login", font=(st.font3, 12), bd=2,
                             cursor="hand2", width=7, bg=st.color5, fg=st.color1, command=self.loginAdmin)
        loginButton.place(x=220, y=240)

    # A Function for login into the system for the Admin
    def loginAdmin(self):
        if self.userName.get() == "" or self.password.get() == "":
            messagebox.showerror("Field Missing", "Please fill all the field")
        else:
            try:
                connection = pymysql.connect(host=cr.host, user=cr.username, password=cr.password,
                                             database=cr.database)
                curs = connection.cursor()
                curs.execute("select * from admin where username=%s and password=%s", (self.userName.get(),
                                                                                       self.password.get()))
                row=curs.fetchone()
                
                if row == None:
                    messagebox.showerror("Error!","Please enter the correct information",
                                         parent=self.window)
                else:
                    self.registerPage()
                    connection.close()
            except Exception as e:
                messagebox.showerror("Error!",f"Error due to {str(e)}",
                                     parent=self.window)

    # If the Admin logged in successfully, this function will display widgets
    # to regiter a new employee
    def registerPage(self):
        self.clearScreen()

        name = Label(self.frame1, text="First Name", font=(st.font2, 15, "bold"),
                     bg=st.color1).place(x=40,y=30)
        self.nameEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.nameEntry.place(x=40,y=60, width=200)

        surname = Label(self.frame1, text="Last Name", font=(st.font2, 15, "bold"),
                        bg=st.color1).place(x=300,y=30)
        self.surnameEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.surnameEntry.place(x=300,y=60, width=200)

        # Calling the function getUID() to get the user id of the last employee
        row = self.getUID()

        uid = Label(self.frame1, text="User ID*", font=(st.font2, 15, "bold"),
                    bg=st.color1).place(x=40,y=100)
        # Displaying the current available user id for the new employee
        self.uidLabel = Label(self.frame1, text=f"{row[0] + 1}", bg=st.color1,
                              fg=st.color3, font=(st.font2, 15))
        self.uidLabel.place(x=40,y=130)

        eamil = Label(self.frame1, text="Email ID", font=(st.font2, 15, "bold"),
                      bg=st.color1).place(x=300,y=100)
        self.emailEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.emailEntry.place(x=300,y=130, width=200)

        designation = Label(self.frame1, text="Designation", font=(st.font2, 15, "bold"),
                            bg=st.color1).place(x=40,y=170)
        self.designationEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.designationEntry.place(x=40,y=200, width=200)

        contact = Label(self.frame1, text="Contact", font=(st.font2, 15, "bold"),
                        bg=st.color1).place(x=300,y=170)
        self.contactEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.contactEntry.place(x=300,y=200, width=200)

        dob = Label(self.frame1, text="Date of Birth", font=(st.font2, 15, "bold"),
                    bg=st.color1).place(x=40,y=240)
        self.dobEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.dobEntry.place(x=40,y=270, width=200)

        joinningdate = Label(self.frame1, text="Joinning Date", font=(st.font2, 15, "bold"),
                             bg=st.color1).place(x=300,y=240)
        self.joinningDateEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.joinningDateEntry.place(x=300,y=270, width=200)

        gender = Label(self.frame1, text="Gender", font=(st.font2, 15, "bold"),
                       bg=st.color1).place(x=40,y=310)
        self.genderEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.genderEntry.place(x=40,y=340, width=200)

        address = Label(self.frame1, text="Address", font=(st.font2, 15, "bold"),
                        bg=st.color1).place(x=300,y=310)
        self.addressEntry = Entry(self.frame1, bg=st.color4, fg=st.color1, font=(st.font2, 15))
        self.addressEntry.place(x=300,y=340, width=200)

        submitButton = Button(self.frame1, text='Submit', font=(st.font3, 12), bd=2,
                              command=self.submitData, cursor="hand2",
                              bg=st.color5,fg=st.color1).place(x=50,y=389,width=100)

        register_face = Button(self.frame1, text="Capture Face", font=(st.font3, 12), bd=2,
                               cursor="hand2", width=7, command=self.main, bg=st.color5,fg=st.color1)
        register_face.place(x=350, y=389, width=100)

    # This function returns the last or max user id from the employee_register table
    def getUID(self):
        try:
            connection = pymysql.connect(host=cr.host, user=cr.username, password=cr.password,
                                         database=cr.database)
            curs = connection.cursor()
            curs.execute("select MAX(uid) from employee_register")
            row = curs.fetchone()
            # Close the connection
            connection.close()
            # Return row
            return row

        except Exception as e:
            messagebox.showerror("Error!",f"Error due to {str(e)}",parent=self.window)

    # This function enters the data of the new employee into the employee_register
    # table.
    def submitData(self):

        if (self.nameEntry.get() == "" or self.surnameEntry.get() == "" or self.emailEntry.get() == "" or
                self.designationEntry.get() == "" or
                self.contactEntry.get() == "" or
                self.dobEntry.get() == "" or
                self.joinningDateEntry.get() == "" or
                self.genderEntry.get() == "" or
                self.addressEntry.get() == ""):
            messagebox.showwarning("Empty Field", "All fields are required", parent = self.window)
        else:
            try:
                connection = pymysql.connect(host=cr.host, user=cr.username, password=cr.password, database=cr.database)
                curs = connection.cursor()

                curs.execute("insert into employee_register (f_name,l_name,email,designation,contact,dob,join_date,gender,address) values(%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                                        (
                                            self.nameEntry.get(),
                                            self.surnameEntry.get(),
                                            self.emailEntry.get(),
                                            self.designationEntry.get(),
                                            self.contactEntry.get(),
                                            self.dobEntry.get(),
                                            self.joinningDateEntry.get(),
                                            self.genderEntry.get(),
                                            self.addressEntry.get()
                                        ))
                connection.commit()
                connection.close()
                messagebox.showinfo('Done!', "The data has been submitted")
                self.resetFields()

            except Exception as e:
                messagebox.showerror("Error!",f"Error due to {str(e)}",parent=self.window)

    # This function resets all the fields for register an employee
    def resetFields(self):
        self.nameEntry.delete(0, END)
        self.surnameEntry.delete(0, END)
        # Updating the user id label with the next available uid from the table
        row = self.getUID()
        self.uidLabel.config(text=f"{row[0] + 1}")

        self.emailEntry.delete(0, END)
        self.designationEntry.delete(0, END)
        self.contactEntry.delete(0, END)
        self.dobEntry.delete(0, END)
        self.joinningDateEntry.delete(0, END)
        self.genderEntry.delete(0, END)
        self.addressEntry.delete(0, END)

    # Function to clear all the widgets from the frame1
    def clearScreen(self):
        for widget in self.frame1.winfo_children():
            widget.destroy()

    # A function to destroy the tkinter window
    def exit(self):
        self.window.destroy()


    # Create the 'images' folder if it doesn't exist
    image_folder = 'images'
    os.makedirs(image_folder, exist_ok=True)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        messagebox.showerror("Error", "Could not open the camera.")

    def capture_image(self):
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            messagebox.showerror("Error", "Could not open the camera.")
            return

        ret, frame = camera.read()

        if ret:
            image_name = simpledialog.askstring("Image Name", "Enter a name for the image (without extension):")
            if image_name=="":
                messagebox.showerror("error","Name cannot be blank")
                return

            else:                 # Create the 'images' folder if it doesn't exist
                image_folder = 'images'
                os.makedirs(image_folder, exist_ok=True)
                image_path = os.path.join(image_folder, f"{image_name}.jpg")
                cv2.imwrite(image_path, frame)
                messagebox.showinfo("Image Saved", f"Image saved as {image_path}")

            camera.release()

    def update_frame(self):
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
            video_label.img = photo  # Keep a reference to the image
            video_label.config(image=photo)
        video_label.after(10, self.update_frame)  # Update every 10ms
                

    def main(self):
        self.clearScreen()

        global cap
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Could not open the camera.")
            return

        Capture_button = Button(self.frame1, text="Capture", font=(st.font3, 12), bd=2,
                                cursor="hand2", width=7, command=self.capture_image,
                                bg=st.color5, fg=st.color1)
        Capture_button.place(x=150,y=405, width=200)

        global video_label
        video_label = tkinter.Label(self.frame1)
        video_label.place(x=10, y=0,width=520,height=400)

        Note = Label(self.frame1, text="Press (CLEAR) After capturing photo", font=(st.font1, 11),
                     bg=st.color1, fg=st.color3)
        Note.place(x=10, y=440)

        self.update_frame()

# The main function
if __name__ == "__main__":
    root = Tk()
    obj = LoginSystem(root)
    root.mainloop()
