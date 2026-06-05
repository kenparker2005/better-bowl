% Generates the ground-truth H matrix for tests/test_homography.py.
% Run via: matlab -batch "run('tests/matlab_reference/verify_h.m')"

worldPoints = [
     0          60;
    -1          59;
     1          59;
    -41.5/24    0;
     41.5/24    0
];

imagePoints = [
    540   200;
    400   220;
    680   220;
    200   900;
    880   900
];

H = computeHomography(imagePoints, worldPoints);

fprintf('H_BEGIN\n');
fprintf('%.17g %.17g %.17g\n', H(1,1), H(1,2), H(1,3));
fprintf('%.17g %.17g %.17g\n', H(2,1), H(2,2), H(2,3));
fprintf('%.17g %.17g %.17g\n', H(3,1), H(3,2), H(3,3));
fprintf('H_END\n');

for i = 1:size(imagePoints,1)
    pt = applyHomography(H, imagePoints(i,:));
    fprintf('PROJ %d %.17g %.17g\n', i, pt(1), pt(2));
end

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
