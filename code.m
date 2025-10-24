function real_time_hr_monitor()
    %% ============================================================
    %  REAL-TIME HEART RATE MONITORING FROM FACE (rPPG + ML)
    % ============================================================

    clc; clear; close all;

    % --- Setup Webcam and Face Detector ---
    cam = webcam;
    faceDetector = vision.CascadeObjectDetector();

    % --- Parameters ---
    fs = 20;
    N = 200;
    greenSignal = zeros(1,N);
    frameCount = 0;
    [b,a] = butter(2,[0.7 4]/(fs/2),'bandpass');

    trainedData = [];
    trainedBPM = [];

    % --- Display Setup ---
    hFig = figure('Name', 'AI Heart Rate Monitor', 'NumberTitle', 'off');
    movegui(hFig, 'center');

    % --- Main Loop ---
    while ishandle(hFig)
        frame = snapshot(cam);
        bbox = step(faceDetector, frame);
        if ~isempty(bbox)
            face = bbox(1,:);
            frame = insertShape(frame,'Rectangle',face,'LineWidth',2,'Color','red');
            forehead = imcrop(frame,[face(1)+0.3*face(3), face(2)+0.1*face(4), 0.4*face(3), 0.2*face(4)]);
            greenChannel = double(forehead(:,:,2));
            avgGreen = mean(greenChannel(:));

            frameCount = frameCount + 1;
            greenSignal(mod(frameCount-1,N)+1) = avgGreen;

            if frameCount >= N
                filteredSignal = filtfilt(b,a,greenSignal);
                L = length(filteredSignal);
                Y = fft(filteredSignal);
                P2 = abs(Y/L);
                P1 = P2(1:floor(L/2)+1);
                P1(2:end-1) = 2*P1(2:end-1);
                f = fs*(0:(L/2))/L;
                [~,idx] = max(P1);
                bpm = f(idx)*60;

                if bpm < 40 || bpm > 180
                    bpm = NaN;
                end

                % --- Machine Learning Smoothing ---
                featureWindow = filteredSignal(end-4:end);
                featureMean = mean(featureWindow);
                featureStd = std(featureWindow);
                features = [featureMean, featureStd, bpm];

                if length(trainedBPM) > 10
                    mdl = fitrlinear(trainedData, trainedBPM, 'Learner', 'leastsquares');
                    bpmPred = predict(mdl, features);
                    bpm = 0.5*bpm + 0.5*bpmPred;
                end

                trainedData = [trainedData; features];
                trainedBPM = [trainedBPM; bpm];

                % ✅ Replace persistent with static variable using nested scope
                if ~exist('bpmHistory','var')
                    bpmHistory = bpm;
                end
                bpmHistory = [bpmHistory bpm];
                if numel(bpmHistory) > 5
                    bpmHistory = bpmHistory(end-4:end);
                end
                bpm = mean(bpmHistory, 'omitnan');

                txt = sprintf('Heart Rate: %.1f bpm', bpm);
                frame = insertText(frame,[10 10],txt,'FontSize',18,'BoxColor','yellow','BoxOpacity',0.6);
            end
        else
            frame = insertText(frame,[10 10],'Face Not Detected','FontSize',18,'BoxColor','red','BoxOpacity',0.6);
        end

        subplot(2,1,1);
        imshow(frame); title('Real-Time Face Detection');

        subplot(2,1,2);
        plot(greenSignal,'g','LineWidth',1);
        title('Raw Green Channel Signal');
        xlabel('Frame'); ylabel('Intensity');
        ylim([min(greenSignal)-5, max(greenSignal)+5]);
        drawnow;
        pause(1/fs);
    end

    clear cam;
    close all;
    disp('Heart Rate Monitoring Stopped.');
end