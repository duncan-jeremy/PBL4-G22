#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


class Config:
    """Read, validate and save projector settings (JSON)."""

    def __init__(self, filename):
        """Load all settings so we only read from disk once"""

        self.__filename = Path(filename)

        with open(self.__filename) as file:
            self.__settings = json.load(file)

        self.__validate()

    def get(self, name, default=None):
        """Return the requested config value"""
        value = self.__settings.get(name, default)
        return tuple(value) if isinstance(value, list) else value

    def __validate(self):
        """Validate general configuration settings"""

        if not isinstance(self.__settings, dict):
            raise ValueError("Invalid configuration file/format")

        #projector resolution
        resolution = self.get("projector_resolution_px")
        if not isinstance(resolution, tuple) or len(resolution) != 2:
            raise ValueError("Invalid configuration setting: projector_resolution_px")
        for dimension in resolution:
            if type(dimension) is not int or dimension <= 0:
                raise ValueError("Invalid configuration setting: projector_resolution_px")

        #other positive numerical settings
        for key in ("lens_distance_cm", "single_projection_width_cm", "gamma"):
            value = self.get(key)
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid configuration setting: {key}")

        #physical projection overlap
        if self.get("lens_distance_cm") >= self.get("single_projection_width_cm"):
            raise ValueError("Invalid overlap, check settings: single_projection_width_cm, lens_distance_cm")
            
        #default projector side
        if self.get("default_side") not in ("left", "right"):
            raise ValueError("Invalid configuration setting: default_side")

        #optional camera calibration
        geometry = self.get("geometry")
        if geometry is not None:
            self.__validate_geometry(geometry)

    def __validate_geometry(self, geometry):
        """Validate automatic calibration (via camera) settings"""

        if not isinstance(geometry, dict):
            raise ValueError("Invalid configuration setting: geometry")

        #required settings
        for key in ("canvas_size", "overlap_px", "left_width", "left_matrix", "right_matrix"):
            if key not in geometry:
                raise ValueError(f"Invalid configuration setting: geometry -> Missing calibration key: {key}")

        #canvas dimensions
        canvas_size = geometry["canvas_size"]
        if not isinstance(canvas_size, list) or len(canvas_size) != 2:
            raise ValueError("Invalid configuration setting: geometry -> canvas_size")

        for dimension in canvas_size:
            if type(dimension) is not int or dimension <= 0:
                raise ValueError("Invalid configuration setting: geometry -> canvas_size")

        combined_width_px = canvas_size[0]

        #left image width
        left_width = geometry["left_width"]
        if type(left_width) is not int or not 0 < left_width < combined_width_px:
            raise ValueError("Invalid configuration setting: geometry -> left_width")

        #overlap width
        overlap_px = geometry["overlap_px"]
        if type(overlap_px) is not int or not 2 <= overlap_px < left_width:
            raise ValueError("Invalid configuration setting: geometry -> overlap_px")

        #projector transformation matrices
        for key in ("left_matrix", "right_matrix"):
            try:
                matrix = np.array(geometry[key], dtype=float)
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f"Invalid configuration setting: geometry -> Invalid transformation matrix: {key}")

            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid configuration setting: geometry -> Invalid transformation matrix: {key}")

            if np.linalg.matrix_rank(matrix) != 3:
                raise ValueError(f"Invalid configuration setting: geometry -> Singular transformation matrix: {key}")

    def save_geometry(self, geometry):
        """Validate and save automatic calibration settings"""

        #validate new calibration settings
        self.__validate_geometry(geometry)

        #copy existing settings and update geometry
        settings = self.__settings.copy()
        settings["geometry"] = geometry

        #write updated settings to a temporary file
        temporary = self.__filename.with_suffix(".tmp")

        try:
            with open(temporary, "w") as file:
                json.dump(settings, file, indent=4, allow_nan=False)

            #replace original configuration file
            temporary.replace(self.__filename)

            #update settings stored in memory
            self.__settings = settings

        finally:
            #remove temporary file if saving failed
            temporary.unlink(missing_ok=True)


class Projector:
    """Prepare and display one side of a stitched image."""

    def __init__(self, config):
        self.__config = config

    def prepare_image(self, filename, side, blend=True):
        """Crop the shared image and apply a brightness mask."""

        #input validation
        if side not in ("left", "right"):
            raise ValueError("Invalid projector side specified")
        if type(blend) is not bool:
            raise ValueError("Invalid blend argument")
        image = cv2.imread(str(filename))
        if image is None:
            raise ValueError(f"Cannot read image: {filename}")

        #get settings from Config class (loaded from json file)
        projector_resolution_px = self.__config.get("projector_resolution_px")
        projector_width_px, projector_height_px = projector_resolution_px
        lens_distance_cm = self.__config.get("lens_distance_cm")
        single_projection_width_cm = self.__config.get("single_projection_width_cm")
        gamma = self.__config.get("gamma")
        geometry = self.__config.get("geometry")

        #use values from automatic calibration if available, otherwise use manual measurements
        if geometry is not None:
            #using values obtained from automatic calibration
            combined_width_px, projector_height_px = geometry["canvas_size"]
            overlap_px = geometry["overlap_px"]
            projector_width_px = geometry["left_width"]
        else:
            #using manual measurements of lens distance, projected image dimensions, etc
            #calculate physical overlap between the two projected images
            overlap_cm = single_projection_width_cm - lens_distance_cm

            #convert physical overlap to pixels
            pixels_per_cm = projector_width_px / single_projection_width_cm
            overlap_px = round(overlap_cm * pixels_per_cm)
            #require at least 2 pixels of overlap (guard against some edge case bugs)
            if not 2 <= overlap_px < projector_width_px:
                raise ValueError("Invalid overlap in pixels")

            #calculate combined image width in pixels
            combined_width_px = 2 * projector_width_px - overlap_px

        #resize the input image to fit the combined projector output, while preserving aspect ratio
        h, w = image.shape[:2]
        scale = min(combined_width_px / w, projector_height_px / h)
        transform = np.float32([[scale, 0, (combined_width_px - w * scale) / 2],
                                [0, scale, (projector_height_px - h * scale) / 2]])
        image = cv2.warpAffine(image, transform, (combined_width_px, projector_height_px))

        #horizontally crop image for the selected projector (left or right) and identify overlap region
        if side == "left":
            image = image[:, :projector_width_px].copy()
            overlap_region = image[:, -overlap_px:]
        else:
            image = image[:, projector_width_px - overlap_px:].copy()
            overlap_region = image[:, :overlap_px]

        #apply brightness blending
        if blend:
            brightness_mask = np.linspace(1, 0, overlap_px, dtype=np.float32)
            if side == "right":
                brightness_mask = brightness_mask[::-1]

            #apply gamma correction to compensate for nonlinear brightness of the projectors (RGB 127-128 is not necessarily 50% brightness, etc)
            brightness_mask = brightness_mask ** (1 / gamma)

            #apply brightness mask to all colour channels
            overlap_region[:] = np.rint(overlap_region * brightness_mask[None, :, None])

        #apply perspective transformation if automatically calibrated
        if geometry is not None:
            matrix = np.array(geometry[side + "_matrix"], dtype=float)
            image = cv2.warpPerspective(image, matrix, projector_resolution_px)

        return image

    def display_image(self, filename, side, blend=True):
        """Display the image until a key is pressed."""
        image = self.prepare_image(filename, side, blend)

        try:
            cv2.namedWindow("Projector", cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
            cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.imshow("Projector", image)
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()


class Calibration:
    """Measure both projections with one stationary camera."""

    def __init__(self, config):
        self.__config = config

    def read_camera(self, pattern, camera_index=0):
        """Capture the left and right checkerboards, one at a time."""

        #input validation
        if not isinstance(pattern, np.ndarray) or pattern.size == 0:
            raise ValueError("Invalid checkerboard pattern")
        if type(camera_index) is not int or camera_index < 0:
            raise ValueError("Invalid camera index")

        #validate checkerboard dimensions and data type
        projector_width_px, projector_height_px = self.__config.get("projector_resolution_px")
        if pattern.shape != (projector_height_px, projector_width_px):
            raise ValueError("Invalid checkerboard dimensions")
        if pattern.dtype != np.uint8:
            raise ValueError("Invalid checkerboard data type")

        #initialize camera
        camera = cv2.VideoCapture(camera_index)
        corners = []

        try:
            if not camera.isOpened():
                raise ValueError("Cannot open camera")

            #request camera resolution
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

            #capture each projected checkerboard separately
            for side in ("left", "right"):
                input(f"Set RIGHT MacBook to {'black' if side == 'left' else 'checkerboard'}, then press Enter: ")

                cv2.namedWindow("Projector", cv2.WINDOW_NORMAL)
                cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                cv2.imshow("Projector", pattern if side == "left" else np.zeros_like(pattern))
                cv2.waitKey(300)

                #allow exposure to settle and discard old frames
                end_time = time.monotonic() + 3
                frame = None
                while time.monotonic() < end_time:
                    cv2.waitKey(1)
                    success, frame = camera.read()
                    if not success or frame is None or frame.size == 0:
                        raise ValueError("Cannot read camera")

                if frame is None:
                    raise ValueError("Cannot read camera")

                #convert camera image to grayscale
                gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                #detect checkerboard corners
                flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                found, points = cv2.findChessboardCorners(gray_image, (9, 5), flags)
                if not found or points is None:
                    raise ValueError(f"Cannot detect {side} checkerboard; check camera view and focus")

                #refine detected corner coordinates to subpixel accuracy -- required, otherwise it fails to detect the pattern
                points = cv2.cornerSubPix(gray_image, points, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))

                #validate detected corner coordinates
                if points is None or points.size != 90 or not np.isfinite(points).all():
                    raise ValueError(f"Invalid {side} checkerboard corners")

                #arrange corners from top-left to bottom-right (ensuring consistent ordering for both projectors)
                points = points.reshape(5, 9, 2)
                if points[0, 0, 1] > points[-1, 0, 1]:
                    points = points[::-1]
                if points[0, 0, 0] > points[0, -1, 0]:
                    points = points[:, ::-1]

                #save detected corners
                corners.append(points.reshape(-1, 2))

                cv2.destroyAllWindows()
                cv2.waitKey(1)

        finally:
            camera.release()
            cv2.destroyAllWindows()

        return corners

    def calculate_geometry(self, corners):
        """Calculate a common rectangular canvas and both projector transforms."""

        #input validation
        if not isinstance(corners, (list, tuple)) or len(corners) != 2:
            raise ValueError("Invalid checkerboard corner data")
        for points in corners:
            if not isinstance(points, np.ndarray) or points.shape != (45, 2):
                raise ValueError("Invalid checkerboard corner coordinates")
            if points.dtype not in (np.float32, np.float64) or not np.isfinite(points).all():
                raise ValueError("Invalid checkerboard corner coordinates")

        #get settings from Config class (loaded from json file)
        projector_width_px, projector_height_px = self.__config.get("projector_resolution_px")

        #calculate known checkerboard intersections in projector pixel coordinates
        checkerboard_x = np.linspace(projector_width_px * 0.05, projector_width_px * 0.95, 11).astype(int)
        checkerboard_y = np.linspace(projector_height_px * 0.05, projector_height_px * 0.95, 7).astype(int)
        points = np.float32([(x - 0.5, y - 0.5) for y in checkerboard_y[1:-1] for x in checkerboard_x[1:-1]])

        #calculate projector transformation matrices (calculate how each projected checkerboard is distorted relative to the original image)
        left_transform, _ = cv2.findHomography(points, corners[0], 0)
        right_transform, _ = cv2.findHomography(points, corners[1], 0)

        #validate projector transformation matrices
        for matrix in (left_transform, right_transform):
            if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError("Invalid projector transformation matrix")
            if np.linalg.matrix_rank(matrix) != 3:
                raise ValueError("Singular projector transformation matrix")

        #use the left projector as the coordinate system for the shared image
        right_to_left = np.linalg.inv(left_transform) @ right_transform

        #define the corners of the right projector image
        rectangle = np.float32([
            [0, 0],
            [projector_width_px - 1, 0],
            [projector_width_px - 1, projector_height_px - 1],
            [0, projector_height_px - 1]
        ])

        #map the right projector corners into the left projector coordinate system
        right_projection_corners = cv2.perspectiveTransform(rectangle[None], right_to_left)[0]
        if not np.isfinite(right_projection_corners).all() or not cv2.isContourConvex(right_projection_corners):
            raise ValueError("Invalid right projector geometry")

        #calculate a conservative rectangle inside the right projection
        x0 = int(np.ceil(max(right_projection_corners[0, 0], right_projection_corners[3, 0])))
        x1 = int(np.floor(min(right_projection_corners[1, 0], right_projection_corners[2, 0])))
        y0 = max(0, int(np.ceil(max(right_projection_corners[0, 1], right_projection_corners[1, 1]))))
        y1 = min(projector_height_px - 1, int(np.floor(min(right_projection_corners[2, 1], right_projection_corners[3, 1]))))

        #validate horizontal overlap and shared vertical region
        if not 0 < x0 < projector_width_px - 1 < x1 or y1 <= y0:
            raise ValueError("Projectors need horizontal overlap and a shared vertical region")

        #verify that the rectangle lies entirely inside the right projection
        for point in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            if cv2.pointPolygonTest(right_projection_rectangle, point, True) < -0.01:
                raise ValueError("Projector angle too large; reposition and retry")

        #calculate combined image dimensions and overlap
        combined_width_px = x1 + 1
        combined_height_px = y1 - y0 + 1
        overlap_px = projector_width_px - x0

        #calculate transformation matrices for the cropped images
        left_matrix = np.array([
            [1, 0, 0],
            [0, 1, y0],
            [0, 0, 1]
        ], dtype=float)

        right_matrix = np.linalg.inv(right_to_left) @ np.array([
            [1, 0, x0],
            [0, 1, y0],
            [0, 0, 1]
        ], dtype=float)

        #return geometric calibration settings
        return {
            "canvas_size": [combined_width_px, combined_height_px],
            "left_width": projector_width_px,
            "overlap_px": overlap_px,
            "left_matrix": left_matrix.tolist(),
            "right_matrix": right_matrix.tolist()
        }


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Two-projector image stitching")
    sides = parser.add_mutually_exclusive_group()
    sides.add_argument("-left", dest="side", action="store_const", const="left")
    sides.add_argument("-right", dest="side", action="store_const", const="right")
    parser.add_argument("image", nargs="?", default=folder / "grid.png")
    parser.add_argument("--no-blend", action="store_true", help="Disable blending for manual projector alignment")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calibrate", action="store_true", help="Measure and save projector geometry")
    modes.add_argument("--pattern", action="store_true", help="Show checkerboard; Space toggles black")
    parser.add_argument("--camera", type=int, default=0, help="Camera index for calibration")
    args = parser.parse_args()

    config = Config(folder / "config.json")
    if args.side is None:
        args.side = config.get("default_side")
    if args.calibrate or args.pattern:
        #for calibrating -- creates a raw checkerboard image, without blending or previous calibration
        width, height = config.get("projector_resolution_px")
        pattern = np.full((height, width), 255, dtype=np.uint8)
        checkerboard_x = np.linspace(width * 0.05, width * 0.95, 11).astype(int)
        checkerboard_y = np.linspace(height * 0.05, height * 0.95, 7).astype(int)
        for y in range(6):
            for x in range(10):
                if (x+y) % 2 == 0:
                    pattern[checkerboard_y[y]:checkerboard_y[y+1], checkerboard_x[x]:checkerboard_x[x+1]] = 0
    if args.calibrate:
        #for left macbook, when calibrating
        calibration = Calibration(config)
        corners = calibration.read_camera(pattern, args.camera)
        geometry = calibration.calculate_geometry(corners)
        config.save_geometry(geometry)
        print("Calibration saved to config.json")
        print("Airdrop/transfer the file to the other macbook.")
    elif args.pattern:
        #for right macbook, used when calibrating
        cv2.namedWindow("Projector", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        visible = True
        while True:
            cv2.imshow("Projector", pattern if visible else np.zeros_like(pattern))
            key = cv2.waitKey(0)
            if key == 32:
                visible = not visible
            else:
                break
        cv2.destroyAllWindows()
    else:
        #regular image display (not calibration or checkerboard pattern)
        Projector(config).display_image(args.image, args.side, not args.no_blend)
