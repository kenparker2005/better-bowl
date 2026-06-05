%% bowlbetter.m
% Manual bowling ball trajectory -> top-down view
% Robust input handling: click / space / enter

clc; clear; close all;

%%
% 1) UNIVERSAL LANE GEOMETRY (FEET)
laneWidth = 41.5/12;
halfLane  = laneWidth/2;
pinDist   = 60;

% Known world points (top view)
worldPoints = [
     0         pinDist;      % 1-pin
    -1         pinDist-1;    % 7-pin
     1         pinDist-1;    % 10-pin
    -halfLane  0;            % foul-left
     halfLane  0             % foul-right
];

%%
% 2) LOAD VIDEO
filename = 'Video Project 1.mp4';
video = VideoReader(filename);
fps = video.FrameRate;

fprintf('Loaded video | %.2f FPS\n', fps);

%% -------------------------------------------------
% 3) CALIBRATION
video.CurrentTime = 0;
frame = readFrame(video);

figure('Name','Calibration','NumberTitle','off');
imshow(frame);
title({
    'CALIBRATION (5 clicks)'
    'Click in order:'
    '1) Bottom of 1-pin'
    '2) Bottom of 7-pin'
    '3) Bottom of 10-pin'
    '4) Foul line LEFT corner'
    '5) Foul line RIGHT corner'
});

[x, y] = ginput(5);
imagePoints = [x y];

H = computeHomography(imagePoints, worldPoints);

%% -------------------------------------------------
% 4) TRACK BALL (ROBUST INPUT)
% -------------------------------------------------
video.CurrentTime = 0;
ballXY   = [];
ballTime = [];
frameIdx = 0;

fig = figure('Name','Tracking','NumberTitle','off');

disp('--- TRACKING ---');
disp('LEFT CLICK = ball center');
disp('SPACE = skip frame');
disp('ENTER = finish');

while hasFrame(video)
    frame = readFrame(video);
    frameIdx = frameIdx + 1;

    imshow(frame);
    title({
        sprintf('Frame %d | Time %.3f s', frameIdx, (frameIdx-1)/fps)
        'LEFT CLICK = center of ball'
        'SPACE = skip | ENTER = done'
    });

    % Wait for input
    waitforbuttonpress;

    selType = get(fig,'SelectionType');

    if strcmp(selType,'normal')
        % Mouse click
        cp = get(gca,'CurrentPoint');
        bx = cp(1,1);
        by = cp(1,2);

        lanePt = applyHomography(H,[bx by]);
        ballXY(end+1,:) = lanePt;
        ballTime(end+1) = (frameIdx-1)/fps;

    else
        % Key press
        key = get(fig,'CurrentCharacter');

        if key == ' '
            continue
        elseif key == char(13)
            break
        end
    end
end

%% -------------------------------------------------
% 5) VALIDATE TRACKING
% -------------------------------------------------
if isempty(ballXY) || size(ballXY,2) ~= 2
    error('No valid ball clicks recorded. You must LEFT CLICK the ball at least once.');
end

%% -------------------------------------------------
% 6) SIMPLE SMOOTHING (NO TOOLBOX)
% -------------------------------------------------
window = 5;  % moving average window (odd recommended)

xS = movingAverage(ballXY(:,1), window);
yS = movingAverage(ballXY(:,2), window);

%% -------------------------------------------------
% 7) METRICS
% -------------------------------------------------
[~,idx] = max(abs(xS));
breakX = xS(idx);
breakY = yS(idx);

N = min(6,length(xS));
p = polyfit(yS(end-N+1:end), xS(end-N+1:end), 1);
entryAngle = atand(p(1));

%% -------------------------------------------------
% 8) TOP-DOWN PLOT
% -------------------------------------------------
figure('Name','Top View','NumberTitle','off');
hold on;

plot([-halfLane -halfLane],[0 pinDist],'k--');
plot([ halfLane  halfLane],[0 pinDist],'k--');

plot(ballXY(:,1),ballXY(:,2),'bo-');
plot(xS,yS,'r-','LineWidth',2);
plot(breakX,breakY,'ks','MarkerFaceColor','y');

xlabel('Lane Width (ft)');
ylabel('Downlane Distance (ft)');
title(sprintf('Top-View Trajectory | Entry Angle %.2f°',entryAngle));
axis equal; grid on;
xlim([-halfLane halfLane]);
ylim([0 pinDist]);

legend('Lane Edge','Lane Edge','Raw Clicks','Smoothed Path','Breakpoint');
hold off;

disp('--- DONE ---');

%% =================================================
% FUNCTIONS (BASE MATLAB)
% =================================================
function H = computeHomography(p, P)
A = [];
for i = 1:size(p,1)
    x = p(i,1); y = p(i,2);
    X = P(i,1); Y = P(i,2);
    A = [A;
        -x -y -1  0  0  0  x*X y*X X;
         0  0  0 -x -y -1  x*Y y*Y Y];
end
[~,~,V] = svd(A);
h = V(:,end);
H = reshape(h,3,3)';
end

function pt = applyHomography(H,p)
v = H*[p(1); p(2); 1];
pt = [v(1)/v(3), v(2)/v(3)];
end

function y = movingAverage(x,w)
% Simple centered moving average, edge-safe
n = length(x);
y = zeros(size(x));
half = floor(w/2);

for i = 1:n
    i1 = max(1,i-half);
    i2 = min(n,i+half);
    y(i) = mean(x(i1:i2));
end
end
