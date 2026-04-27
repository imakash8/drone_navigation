import cv2
import numpy as np
import time
from dronekit import connect, VehicleMode
from pymavlink import mavutil
import RPi.GPIO as GPIO # pulling in the pi hardware stuff

# setup raspi pin for a targeting light 
# wire an LED to GPIO 18 so we know when it sees the object
GPIO.setmode(GPIO.BCM)
GPIO.setup(18, GPIO.OUT)
GPIO.output(18, GPIO.LOW) # keep it off for now

# connecting to the pixhawk through the pi's serial pins
# using 57600 baud rate which is pretty standard for telemetry
print("trying to connect... cross your fingers")
drone = connect('/dev/serial0', baud=57600, wait_ready=True)

cam = cv2.VideoCapture(0) # grabbing the usb or ribbon cam
cam.set(3, 640)
cam.set(4, 480)

# how big the thing should look on screen. change this if it crashes into you
magic_area_number = 8000  

def get_in_the_air(alt):
    print("checking if we can fly")
    while not drone.is_armable:
        time.sleep(1) # just wait
    
    drone.mode = VehicleMode("GUIDED")
    drone.armed = True
    
    while not drone.armed:
        time.sleep(1)
        
    print("going up!")
    drone.simple_takeoff(alt)
    
    while True:
        # wait till we get high enough
        if drone.location.global_relative_frame.alt >= alt * 0.95:
            print("we are up")
            break
        time.sleep(1)

def move_it(vx, vy, vz):
    # some mavlink magic i found on stackoverflow to move using velocity
    # don't touch the bitmask unless you know what you're doing
    msg = drone.message_factory.set_position_target_local_ned_encode(
        0, 0, 0, 
        mavutil.mavlink.MAV_FRAME_BODY_NED, 
        0b0000111111000111, 
        0, 0, 0, 
        vx, vy, vz, 
        0, 0, 0, 
        0, 0)
    drone.send_mavlink(msg)

def look_for_stuff(pic):
    # making it hsv because rgb sucks for tracking lighting changes
    hsv_pic = cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)
    
    # looking for blue stuff right now
    low_b = np.array([100, 150, 0])
    high_b = np.array([140, 255, 255])
    masking = cv2.inRange(hsv_pic, low_b, high_b)
    
    # find the blobs
    blobs, _ = cv2.findContours(masking, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(blobs) > 0:
        biggest_blob = max(blobs, key=cv2.contourArea)
        blob_size = cv2.contourArea(biggest_blob)
        
        if blob_size > 500: # ignore small garbage pixels
            x, y, w, h = cv2.boundingRect(biggest_blob)
            center_x = x + w // 2
            center_y = y + h // 2
            
            # draw some boxes so we know it works on the screen
            cv2.rectangle(pic, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(pic, (center_x, center_y), 5, (0, 0, 255), -1)
            
            return pic, center_x, center_y, blob_size
            
    return pic, 0, 0, 0 # didn't find anything

# ---- the actual script starts here ----

get_in_the_air(5.0) 
print("time to track...")

try:
    while True:
        got_frame, frame = cam.read()
        if not got_frame: 
            continue # skip bad frames
            
        frame, cx, cy, size = look_for_stuff(frame)

        if cx != 0:
            # turn on the pi led to show we see the target!
            GPIO.output(18, GPIO.HIGH)
            
            # math for figuring out how far off center we are
            # 320 and 240 is just half of the 640x480 resolution
            err_x = cx - 320 
            err_y = cy - 240
            err_size = magic_area_number - size

            # p-controller stuff. totally guessed these multiplier numbers, tune them later if it shakes
            v_y = err_x * 0.01 
            v_z = err_y * 0.01 
            v_x = err_size * 0.0002 

            # don't go too fast or it will flip out (cap at 1 m/s)
            v_y = np.clip(v_y, -1.0, 1.0)
            v_z = np.clip(v_z, -1.0, 1.0)
            v_x = np.clip(v_x, -1.0, 1.0)

            move_it(v_x, v_y, v_z)
            print(f"moving... x:{v_x:.2f} y:{v_y:.2f} z:{v_z:.2f}")
            
        else:
            # lost it, turn off led and stop moving so we don't crash
            GPIO.output(18, GPIO.LOW)
            move_it(0, 0, 0)

        cv2.imshow("pi camera feed", frame)
        
        # mash q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("user hit ctrl+c, bailing out")

# wrap it up and clean up the hardware
print("landing the drone now")
drone.mode = VehicleMode("LAND")
GPIO.cleanup() # reset pi pins so we don't fry anything
cam.release()
cv2.destroyAllWindows()
drone.close()
