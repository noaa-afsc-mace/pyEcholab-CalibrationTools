# QuickCal User Guide: Calibration Setup Instructions

Every survey will start with a template file that contains channel IDs for the transceiver configuration of the survey vessel. A copy of the appropriate template should be located in the cruise folder. Vessel-specific files will also be maintained in the [QuickCal GitHub](https://github.com/noaa-afsc-mace/pyEcholab-CalibrationTools/tree/main/QuickCal/ConfigurationTemplates) repository.

These templates are pre-configured with the correct channel IDs and parameters, and you will not need to set up a configuration file from scratch. You only need to update the specific calibration parameters and files for your current survey.

You can set up your calibration using the text-based configuration file, the QuickCal Graphical User Interface (GUI), or a combination of both. Instructions for both methods are provided below. The recommended process is to create a configuration file, filling in all of the information to the best of your knowledge, then use the GUI to make any changes needed as you run and modify the calibration. Every time you run a calibration, a copy of the configuration file as run is made, so changes don't need to be reflected in the original file.

This guide assumes the calibration sphere is in the water and you are ready to set up EK80 for calibration (on-axis and swing) collections, or you are reprocessing a calibration.

## Part 1: Prior to Calibration – Setting the Sound Speed

1. Launch QuickCal via MasterApp.
2. Click **Calculate and Set Environment**.

   ![QuickCal Main GUI](images/quickcal-main-gui.png)

3. Under **CTD-based Calculation**, click **Browse** and navigate to the CTD data collected for the calibration, either `.cnv` (Sea-Bird) or `.csv` (CastAway) file. Note, it is not necessary to use the `binave` version of the processed `.cnv` file.
4. Under **End Depth (m)**, insert the approximate depth of the calibration sphere.

   ![Calculate and Set Environment dialog](images/calculate-and-set-environment.png)

5. Click **Calculate**. A popup should appear showing the environmental conditions at both the transducer face and for the water column between the transducer and the sphere.

   ![CTD Calculation Results popup](images/ctd-calculation-results.png)

6. Click **Save and Close**.
7. Update the EK80 environment accordingly and begin calibration data collection.

QuickCal allows you to search through all calibration recordings for on-axis sphere detections. To simplify the file-specification (see Part 2a/2b, below), set the output directory for your raw files to a calibration- and sequence-specific folder (e.g., separate folders for `cal-survey`, `cal-fasttracking`, etc.) to allow for wildcard filenames to be used in the QuickCal configuration.

## Part 2a: Setting Up a Calibration Configuration File

Open the vessel-specific template (e.g., `QuickCal - Dyson Template.yml`) in a text editor. A copy of the appropriate template should be in the cruise folder. If retrieving a template file from the GitHub repository or MaceApps, download/save a local copy in the cruise folder for editing.

### Under "Global definitions"

1. Update the `output_directory` path to point to an existing folder where the calibration results will be written.
2. Update the `default_ctd` path to point to your CTD file used for Part 1. You must use the complete path and file name of the `.cnv` (Sea-Bird) or `.csv` (CastAway) file.
3. If all of your raw files are (or will be) located in the same directory, set the `raw_input_directory` path to that folder.

### Under "Channel definitions and parameters"

1. For each listed channel, find the `sphere_range` setting and update it to reflect the range of the sphere from the transducer face in meters. If you haven't hung the sphere yet or are unsure if this value will change, put an initial value into this spot, which can be modified later.
2. For each channel, add the appropriate raw files to the `raw_files` list. You can type exact file names or use wildcards (e.g., `*.raw`) to include the entire directory or groups of files from a certain day/time (e.g., `*D20260806*.raw`). File names should be included as a list of strings within the brackets, e.g., 
```
raw_files: [file1.raw, file2.raw]
``` 
or as a hyphenated list, e.g.,
```
raw_files:
- file1.raw
- file2.raw 
```

If you did not set `raw_input_directory` (step 3, above), each file must include the complete path.
3. If necessary, make any additional channel-specific modifications, such as overriding the default sphere size or target strength settings.
4. Save the modified `.yml` file to the cruise folder's calibration folder.
5. Click the **Load Config (YAML)** button at the top of the QuickCal window and load the file you just created.

## Part 2b: Setting Up Calibration Using the GUI

The QuickCal GUI provides a visual interface for updating a template instead of modifying the file directly. It is still helpful to use a template file to initialize settings.

### Load the Template

1. Launch the QuickCal application.
2. In the top toolbar, click the **Load Config (YAML)** button.
3. Navigate to the calibration folder in the cruise folder and select your vessel's template file. If a template is not already there, download the correct template from the [QuickCal GitHub](https://github.com/noaa-afsc-mace/pyEcholab-CalibrationTools/tree/main/QuickCal/ConfigurationTemplates) repository.

### Configure Global Definitions

1. **Output Directory:** Click the **Browse** button next to "Output Directory" to select the folder where results will be saved.
2. **Calibration Area (optional):** Provide a geographic location for the calibration.
3. **Environmental Data:** Click **Browse** next to the CTD File entry to select your `.cnv` or `.csv` file.
4. **Global Calibration Parameters:** Verify that the "Default Sphere Size (mm)", "Sphere Material", "Range Tolerance (m)", and "TS Tolerance (dB)" match your calibration sphere and desired parameters.

### Configure Channel Settings

1. To modify a channel, double-click it in the list, or select it and click **Edit Selected**.
2. In the channel popup, update the **Sphere Range (m)**.
3. In the "Raw Files" list at the bottom of the popup, click **Add Files** to navigate and select the `.raw` files associated with this specific channel.
4. (Optional) Modify any channel-specific detection settings or tolerances. On a channel-by-channel basis, TS tolerance can be replaced by explicitly defining upper and lower bounds. This can be necessary when default collection gains are far from the true values, resulting in large differences between the observed and anticipated TS.
5. Click **Save Channel** to apply your changes. Repeat this process for each channel in the list.

## Part 3: Run the Calibration

1. Once all global and channel settings are correct, you can optionally click **Save Config (YAML)** in the top toolbar to overwrite the template or save your setup as a new file. When you run the calibration, the configuration will automatically be saved as a timestamped file along with your outputs.
2. Click the **RUN CALIBRATION** button in the top right corner to begin processing.
3. Monitor the **Console Output** window at the bottom of the GUI for progress updates, warnings, and completion messages.

Example output during the calibration process should indicate the number of files, the sound speed, frequency bandwidth, and expected sphere TS:

![Console output during calibration](images/console-output-running.png)

Example output at the completion of the calibration process, indicating the location and name of the results file and configuration file:

![Console output at calibration completion](images/console-output-complete.png)

## Part 4: Investigating Calibration Outputs and Reprocessing

A folder called `calibration_output` will be created in the specified output directory. That folder will contain two files and a folder called `plots`.

### `CalibrationSummary_DXXXXXX-TXXXXXX.csv`

The results of the calibration will be saved in the form of a channel-by-channel CSV file. The datetime in the file name will indicate when the calibration was run and is not related to the time of the data collection. The columns of the CSV file are:

* `calibration_id`: Unique timestamp to the calibration matching the original output filename
* `calibration_area`: User-defined calibration area
* `latitude`: Latitude of first ping at start of calibration
* `longitude`: Longitude of first ping at start of calibration
* `frequency`: Channel frequency
* `channel_id`: EK80 channel ID, containing the transceiver and transducer information
* `on_axis_start_time`: Time of first on-axis ping included
* `on_axis_end_time`: Time of last on-axis ping included
* `sphere_size`: Diameter in mm of the calibration sphere
* `pulse_duration`: Pulse duration in ms
* `sound_speed`: Sound speed in m/s
* `absorption_coefficient`: Absorption coefficient in dB/m
* `ping_count`: Number of pings included (i.e., number of single target detections)
* `reference_ts`: Expected target strength of the sphere
* `observed_ts`: Observed mean target strength of the detected sphere targets
* `observed_ts_std`: Target strength standard deviation of the detected sphere targets
* `target_range_m`: Observed mean range of the detected sphere targets
* `reference_nasc`: Expected NASC of the integration window around the sphere targets
* `observed_nasc`: Observed NASC of the integration window around the sphere targets
* **`gain`: Calculated gain** (To be inserted into .ecs file)
* **`sa_correction`: Calculated sA correction** (To be inserted into .ecs file)
* `calc_sv_gain`: Calculated Sv gain (`gain` + `sa_correction`)
* `files_used`: List of raw files included in calibration

### `CalibrationSummary_DXXXXXX-TXXXXXX.yml`

Every time a calibration is run, the current parameters are saved in a new corresponding configuration file. The datetime in the file name will indicate when the calibration was run and is not related to the time of the data collection.

### `plots` Folder

For every channel in the calibration, two figures are made. The first is an echogram, containing only the pings where valid on-axis sphere detections exist (i.e., all of the pings included in the calibration results).

![Example output echogram](images/echogram-example.png)

The second plot contains four diagnostic subplots that can be used to identify if non-sphere targets have been included, or modifications to the detection parameters are necessary for that channel. Note that unlike the calibration summary and settings, these figures are overwritten each time a new calibration is run. If you want to keep specific files after a certain run, rename the file.

![Four diagnostic subplots](images/diagnostic-subplots.png)

* *Top left*: Frequency distribution of target strengths for the included sphere target detections.
* *Top right*: Beam positions of the included sphere target detections. Note that these are quantized and will appear to fall in a gridded pattern rather than a random distribution.
* *Bottom left*: Sphere target range over time.
* *Bottom right*: Sphere target TS as a function of time.

### Creating Bad Data Regions

If you have identified the need to remove fish or other noise from the calibration, you can use QuickCal to create an Echoview file, remove bad data regions, and rerun the calibration with those regions excluded. QuickCal will generate a single Echoview file containing all the data being included in the calibration.

1. With an Echoview license dongle with scripting inserted into your PC, click the **Generate Bad Data Regions** button at the top of the QuickCal window.
2. Specify the name for the Echoview file, click **Save**, and QuickCal will generate a file via COM scripting. This may take a few minutes, and a popup will remain on the screen while the file is being made.
3. When the file is created, a popup will provide you with the instructions.

   ![Next Steps popup after generating Echoview file](images/echoview-next-steps-popup.png)

4. Open the Echoview file generated by QuickCal.
5. You can create bad data regions on a single channel, some channels, or all channels. If there are many fish, the recommended process is to navigate to a single channel (e.g., the 18 kHz). If you have identified interfering targets on a specific channel, create regions on that channel. Draw your vertical bad data regions using the vertical selection tool. The regions should be purple, "Bad data (no data)" region type.

   ![Echoview vertical selection tool](images/echoview-vertical-selection-tool.png)

6. When all of your regions are drawn, export the region definitions from **Echogram > Export > Regions > Definitions...** and save your `.evr` file.

   ![Echoview Export Regions Definitions menu](images/echoview-export-regions-menu.png)

7. In QuickCal, click **Load bad data regions** and select the `.evr` file you just exported.
8. Run your calibration again and verify that your bad data regions have been excluded in your updated echogram images.

Channel-specific bad data regions can also be created and loaded by selecting a channel from the Channels list and clicking **Edit Selected**. You can then browse for a `.evr` file under the Channel Info section at the top of the Edit Channel window. Be sure to click **Save Channel** after any modifications to the Edit Channel window.

**Original output echogram:**

![Original output echogram](images/echogram-example.png)

**Bad data region:**

![Bad data region marked in Echoview](images/echoview-bad-data-region.png)

**After bad data removal:**

![Echogram after bad data removal](images/echogram-after-bad-data-removal.png)

## Example – DY2604

Included in the `MACEApps\applications\QuickCal\resources` folder is a configuration file for the DY2604 calibration that was conducted on 06 Aug 2026 labeled `QuickCal - MACE Example DY2604.yml` and can be used to run a test to ensure QuickCal is operating correctly in your WinPython installation and test how to make changes to calibration configuration.

In addition to the sphere and detection settings, the following have already been defined in this file:

* CTD file
* Raw file input directory
* Channel-specific raw file names
* Channel-specific sphere ranges

To perform a calibration:

1. Create a local copy of `QuickCal - MACE Example DY2604.yml`
2. In the new copy of the configuration file, modify `output_directory` to an accessible folder on your computer
3. Confirm that the drive names for the cloud and `MaceAcoustic2` drives match your own drive mapping
4. Launch MasterApp
5. Launch QuickCal
6. Using the **Load Config (YAML)** button, navigate to your copy of the DY2604 configuration file
7. Once loaded, review the loaded parameters and paths
8. Use the **RUN CALIBRATION** button to process the calibration
9. In File Explorer, navigate to your defined output directory and review the calibration summary `.csv` file and figures
