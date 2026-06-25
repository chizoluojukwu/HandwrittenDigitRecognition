import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import ImageGrab
from Prediction import predict


class GUI():
    def __init__(self):
        
        self._build_ui()


    def _build_ui(self):
        self.mainWindow = tk.Tk()
        self.mainWindow.title("Handwritten Digit Recognition")
        self.mainWindow.geometry("600x500")

        self.mainWindow.columnconfigure(0, weight=1)
        self.mainWindow.rowconfigure(0, weight=1)

        

        self.canvasFrame = ttk.Frame(self.mainWindow)
        self.canvasFrame.grid(column=0, row=0, sticky="nsew")
        self.canvasFrame.columnconfigure(0, weight=1)

        self.title_label = ttk.Label(self.canvasFrame, text="Handwritten Digit Recognition", font=('Algerian', 25), foreground='blue')
        self.title_label.grid(column=0, row=0, sticky="nsew")


        self.canvas = tk.Canvas(self.canvasFrame, bg="black")
        self.canvas.grid(column=0, row=1, sticky="nsew")
        
        self.canvas.bind("<Button-1>", lambda e: self._activate_draw_function(e))

        self.buttons_frame = ttk.Frame(self.mainWindow)
        self.buttons_frame.grid(column=0, row=1, sticky="sew")


        self.clear_canvas_button = ttk.Button(self.buttons_frame, text="1. Clear Canvas", command=self._clear_widget, width=30)
        self.clear_canvas_button.grid(column=0, row=0, sticky="nsew")
        
        self.predict_button = ttk.Button(self.buttons_frame, text="2. Prediction", command=self.init_nn_model, width=30)
        self.predict_button.grid(column=1, row=0, sticky="nsew")
        
        self.result_label = ttk.Label(self.canvasFrame, font=('Algerian', 20))
        
        

        self.mainWindow.mainloop()
        
    def _clear_widget(self):
        self.canvas.delete("all")
        

    def _activate_draw_function(self, event):
        self.lastx, self.lasty = None, None

        self.canvas.bind('<B1-Motion>', lambda e: self._draw_lines(e))
        self.lastx, self.lasty = event.x, event.y

    def _draw_lines(self, event):
        x, y = event.x, event.y

        self.canvas.create_line(self.lastx, self.lasty, x, y, width=30, fill="white", capstyle="round", smooth=True, splinesteps=12)
        self.lastx, self.lasty = x, y

    def _display_result(self, result):
        self.result_label.configure(text="Digit = " + str(result))
        self.result_label.grid(column=0, row=0, sticky="nsew")


    def init_nn_model(self):
        # This was the suggested solution by Copilot but the image size seems to be the same way except i'm tripping
        self.mainWindow.update_idletasks()
        x = self.canvas.winfo_rootx()
        y = self.canvas.winfo_rooty()
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()

        """
        x = self.mainWindow.winfo_rootx() + self.canvas.winfo_x()
        y = self.mainWindow.winfo_rooty() + self.canvas.winfo_y()
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()
        """
        
        print(x, x1)
        img = ImageGrab.grab(all_screens=False).crop((x, y, x1, y1)).resize((28, 28))

        img = img.convert("L")
        img.save("test.png")

        img_to_array = np.asarray(img)
        vec = np.zeros((1, 784))
        k = 0
        
        for i in range(28):
            for j in range(28):
                vec[0][k] = img_to_array[i][j]
                k += 1


        Theta1 = np.loadtxt('Theta1.txt') 
        Theta2 = np.loadtxt('Theta2.txt')

        prediction = predict(Theta1, Theta2, (vec / 255)) 
        
        self._display_result(prediction)


GUI()
        


